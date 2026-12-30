#ifdef USE_CUDNN
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/vision/alignment.cuh"
#include "infini_train/src/kernels/cuda/vision/batch_norm.cuh"
#include "infini_train/src/kernels/cuda/vision/common.cuh"
#include "infini_train/src/kernels/cuda/vision/depthwise.cuh"
#include "infini_train/src/kernels/cuda/vision/direct_conv.cuh"
#include "infini_train/src/kernels/cuda/vision/graph_branch.h"
#include "infini_train/src/kernels/cuda/vision/mma_conv.cuh"
#include "infini_train/src/kernels/cuda/vision/tuning.cuh"
#include "infini_train/src/kernels/cuda/vision/winograd.cuh"

#include <cudnn.h>

namespace infini_train::kernels::cuda {
namespace {

// Pack launch arguments by value so graph replay never dereferences
// metadata owned by a temporary host vector.
struct FilterCasts {
  struct Item {
    const float4 *src;
    uint2 *dst;
    int length;
    int start;
    int channels;
  };
  static constexpr int capacity = 120;
  Item items[capacity];
};
static_assert(sizeof(FilterCasts) + sizeof(int) < 4096);

template <typename Low, bool Pack>
__global__ void CastFilterBatch(
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDACC_VER_MAJOR__ >= 12
    const __grid_constant__ FilterCasts batch,
#else
    const FilterCasts batch,
#endif
    int count) {
  int lo = 0, hi = count - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) / 2;
    if (batch.items[mid].start <= blockIdx.x)
      lo = mid;
    else
      hi = mid - 1;
  }
  const auto item = batch.items[lo];
  if constexpr (Pack) {
    // One warp transposes a group of 32 channels and casts its nine taps.
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int pos = (blockIdx.x - item.start) * kThreads + warp * 32;
    if (pos >= item.length) return;
    __shared__ float shared[kThreads / 32][32 * 9];
    auto src = reinterpret_cast<const float *>(item.src) + pos * 9;
    int ci = pos % item.channels;
    auto dst = reinterpret_cast<Low *>(item.dst) + (pos - ci) * 9 + ci;
#pragma unroll
    for (int j = 0; j < 9; ++j)
      shared[warp][j * 32 + lane] = src[j * 32 + lane];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 9; ++j)
      dst[j * item.channels + lane] = CastElem<Low>(shared[warp][lane * 9 + j]);
    return;
  }
  int j = (blockIdx.x - item.start) * blockDim.x + threadIdx.x;
  if (j >= item.length) return;
  float4 v = item.src[j];
  auto a = Vec2Type<Low>::FromFloat2(make_float2(v.x, v.y));
  auto b = Vec2Type<Low>::FromFloat2(make_float2(v.z, v.w));
  item.dst[j] = make_uint2(*reinterpret_cast<unsigned *>(&a),
                           *reinterpret_cast<unsigned *>(&b));
}

template <bool Pack>
void CastFilterSet(const Ts &src, Ts &dst, DataType dtype) {
  for (size_t i = 0; i < src.size();) {
    FilterCasts batch{};
    int blocks = 0, count = 0;
    for (; count < FilterCasts::capacity && i < src.size(); ++i) {
      auto &w = src[i];
      const auto &dims = w->Dims();
      if (dims.size() != 4) continue;
      if constexpr (Pack) {
        // Full 32-channel tiles stay within one output filter.
        if (dims[2] != 3 || dims[3] != 3 || dims[0] % 8 || dims[1] % 32)
          continue;
      } else if (dims[2] != 1 && dims[1] >= 8) {
        // Unusual spatial filters keep the ordinary per-op cast.
        continue;
      }
      auto elements = w->NumElements();
      if (!elements || elements > 0x7fffffff || elements % 4 ||
          (reinterpret_cast<uintptr_t>(w->DataPtr()) & 15))
        continue;
      auto &y = dst[i];
      y = std::make_shared<Tensor>(w->Dims(), dtype, w->GetDevice());
      if (Pack) y->set_nhwc(true);
      int n = elements / (Pack ? 9 : 4);
      batch.items[count++] = {static_cast<const float4 *>(w->DataPtr()),
                              static_cast<uint2 *>(y->DataPtr()), n, blocks,
                              Pack ? int(dims[1]) : 0};
      blocks += DivUp(n, kThreads);
    }
    if (!count) continue;
    auto st = Stream(src.front());
    if (dtype == DataType::kBFLOAT16)
      CastFilterBatch<__nv_bfloat16, Pack>
          <<<blocks, kThreads, 0, st>>>(batch, count);
    else
      CastFilterBatch<__half, Pack><<<blocks, kThreads, 0, st>>>(batch, count);
    CUDA_CHECK(cudaGetLastError());
  }
}
Ts CastConvWeights(Ts src, DataType dtype) {
  Ts dst(src.size());
  CastFilterSet<false>(src, dst, dtype);
  CastFilterSet<true>(src, dst, dtype);
  return dst;
}

void Check(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
}
#define DNN(call) Check((call), #call)

template <typename D, auto Create, auto Destroy>
struct Descriptor {
  D value{};
  Descriptor() { DNN(Create(&value)); }
  ~Descriptor() { Destroy(value); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  operator D() const { return value; }
};
using Handle = Descriptor<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using Image = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                         cudnnDestroyTensorDescriptor>;
using Filter = Descriptor<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
                          cudnnDestroyFilterDescriptor>;
using Conv =
    Descriptor<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
               cudnnDestroyConvolutionDescriptor>;

cudnnHandle_t GetHandle(const T &x) {
  thread_local std::map<int, Handle> handles;
  auto &h = handles[x->GetDevice().index()];
  cudaStream_t req = Stream(x);
  cudaStream_t bound = nullptr;
  DNN(cudnnGetStream(h, &bound));
  if (bound != req) DNN(cudnnSetStream(h, req));
  return h;
}

void SetImage(Image &desc, const Shape &s) {
  CHECK_EQ(s.size(), 4);
  DNN(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                 s[0], s[1], s[2], s[3]));
}

// ============================================================================
// Cache deterministic cuDNN plans for NCHW FP32 convolution.
// Forward and 1x1 data gradients use a restricted engine set to
// preserve the accumulation order at activation boundaries.

// ============================================================================

struct V9PlanEntry {
  cudnnBackendDescriptor_t plan = nullptr;
  int64_t ws_size = 0;
  bool valid = false;
  bool attempted = false;
  // Intentionally not destroyed during static/thread_local teardown to avoid
  // racing with CUDA runtime destruction (matching CudaStream /
  // CudaBlasHandle).
};

cudnnBackendDescriptor_t MakeV9Tensor(int64_t uid, int64_t d0, int64_t d1,
                                      int64_t d2, int64_t d3) {
  cudnnBackendDescriptor_t t = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &t));
  cudnnDataType_t dt = CUDNN_DATA_FLOAT;
  int64_t al = 16;
  int64_t dims[4] = {d0, d1, d2, d3};
  int64_t str[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DATA_TYPE,
                               CUDNN_TYPE_DATA_TYPE, 1, &dt));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DIMENSIONS,
                               CUDNN_TYPE_INT64, 4, dims));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
                               4, str));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64,
                               1, &uid));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                               CUDNN_TYPE_INT64, 1, &al));
  DNN(cudnnBackendFinalize(t));
  return t;
}

V9PlanEntry &GetOrBuildV9Plan(cudnnHandle_t h, int mode, const T &x, const T &w,
                              const T &y, int s, int p, cudaStream_t st) {
  // mode: 0 = FWD, 1 = dX, 2 = dW; assumes groups == 1
  const auto &xd = x->Dims();
  const auto &wd = w->Dims();
  const auto &yd = y->Dims();
  using Key = std::array<int64_t, 12>;
  thread_local std::map<Key, V9PlanEntry> cache;
  auto &entry = cache[Key{x->GetDevice().index(), mode, xd[0], xd[1], xd[2],
                          xd[3], wd[0], wd[2], wd[3], s, p, yd[2]}];
  if (entry.attempted) return entry;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return entry;
  }
  entry.attempted = true;

  auto tx = MakeV9Tensor('x', xd[0], xd[1], xd[2], xd[3]);
  auto tw = MakeV9Tensor('w', wd[0], wd[1], wd[2], wd[3]);
  auto ty = MakeV9Tensor('y', yd[0], yd[1], yd[2], yd[3]);
  cudnnBackendDescriptor_t cdesc = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR,
                                   &cdesc));
  cudnnDataType_t cdt = CUDNN_DATA_FLOAT;
  cudnnConvolutionMode_t cm = CUDNN_CROSS_CORRELATION;
  int64_t pad[2] = {p, p}, str[2] = {s, s}, dil[2] = {1, 1}, nd = 2;
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                               CUDNN_TYPE_DATA_TYPE, 1, &cdt));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                               CUDNN_TYPE_CONVOLUTION_MODE, 1, &cm));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                               CUDNN_TYPE_INT64, 1, &nd));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                               CUDNN_TYPE_INT64, 2, pad));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                               CUDNN_TYPE_INT64, 2, pad));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                               CUDNN_TYPE_INT64, 2, str));
  DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_DILATIONS,
                               CUDNN_TYPE_INT64, 2, dil));
  DNN(cudnnBackendFinalize(cdesc));

  float alpha = 1.f, beta = 0.f;
  cudnnBackendDescriptor_t op = nullptr;
  if (mode == 0) {
    DNN(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR, &op));
    DNN(cudnnBackendSetAttribute(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
    DNN(cudnnBackendSetAttribute(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
    DNN(cudnnBackendSetAttribute(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                                 CUDNN_TYPE_FLOAT, 1, &alpha));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                                 CUDNN_TYPE_FLOAT, 1, &beta));
  } else if (mode == 1) {
    DNN(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR, &op));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, CUDNN_TYPE_FLOAT,
        1, &alpha));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA,
                                 CUDNN_TYPE_FLOAT, 1, &beta));
  } else {
    DNN(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR, &op));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
    DNN(cudnnBackendSetAttribute(op,
                                 CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, CUDNN_TYPE_FLOAT,
        1, &alpha));
    DNN(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA, CUDNN_TYPE_FLOAT,
        1, &beta));
  }
  DNN(cudnnBackendFinalize(op));

  cudnnBackendDescriptor_t og = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                   &og));
  DNN(cudnnBackendSetAttribute(og, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                               CUDNN_TYPE_HANDLE, 1, &h));
  DNN(cudnnBackendSetAttribute(og, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                               CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op));
  if (cudnnBackendFinalize(og) != CUDNN_STATUS_SUCCESS) {
    cudnnBackendDestroyDescriptor(og);
    cudnnBackendDestroyDescriptor(op);
    cudnnBackendDestroyDescriptor(cdesc);
    cudnnBackendDestroyDescriptor(tx);
    cudnnBackendDestroyDescriptor(tw);
    cudnnBackendDestroyDescriptor(ty);
    return entry;
  }

  cudnnBackendDescriptor_t heur = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, &heur));
  cudnnBackendHeurMode_t hm = CUDNN_HEUR_MODE_B;
  DNN(cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                               CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &og));
  DNN(cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_MODE,
                               CUDNN_TYPE_HEUR_MODE, 1, &hm));
  if (cudnnBackendFinalize(heur) != CUDNN_STATUS_SUCCESS) {
    cudnnBackendDestroyDescriptor(heur);
    cudnnBackendDestroyDescriptor(og);
    cudnnBackendDestroyDescriptor(op);
    cudnnBackendDestroyDescriptor(cdesc);
    cudnnBackendDestroyDescriptor(tx);
    cudnnBackendDestroyDescriptor(tw);
    cudnnBackendDestroyDescriptor(ty);
    return entry;
  }

  int64_t ncfg = 0;
  DNN(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                               CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &ncfg,
                               nullptr));
  const int64_t cap_cfg = std::min<int64_t>(ncfg, 24);
  std::vector<cudnnBackendDescriptor_t> cfgs(cap_cfg, nullptr);
  for (auto &c : cfgs)
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &c));
  int64_t got = 0;
  DNN(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                               CUDNN_TYPE_BACKEND_DESCRIPTOR, cap_cfg, &got,
                               cfgs.data()));

  constexpr int64_t kMaxWs = 160LL * 1024 * 1024;
  std::vector<std::pair<cudnnBackendDescriptor_t, int64_t>> candidates;
  int64_t max_ws = 0;
  for (int64_t i = 0; i < got; ++i) {
    cudnnBackendDescriptor_t plan = nullptr;
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                     &plan));
    DNN(cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                                 CUDNN_TYPE_HANDLE, 1, &h));
    DNN(cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfgs[i]));
    if (cudnnBackendFinalize(plan) != CUDNN_STATUS_SUCCESS) {
      cudnnBackendDestroyDescriptor(plan);
      continue;
    }
    int64_t wsz = 0, cnt = 0;
    DNN(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                 CUDNN_TYPE_INT64, 1, &cnt, &wsz));
    if (wsz > kMaxWs) {
      cudnnBackendDestroyDescriptor(plan);
      continue;
    }
    cudnnBackendDescriptor_t eng = nullptr;
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &eng));
    DNN(cudnnBackendGetAttribute(cfgs[i], CUDNN_ATTR_ENGINECFG_ENGINE,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cnt, &eng));
    cudnnBackendNumericalNote_t notes[16];
    int64_t nn = 0;
    cudnnBackendGetAttribute(eng, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                             CUDNN_TYPE_NUMERICAL_NOTE, 16, &nn, notes);
    bool tf32 = false, nondet = false;
    for (int64_t j = 0; j < nn; ++j) {
      if (notes[j] == CUDNN_NUMERICAL_NOTE_TENSOR_CORE ||
          notes[j] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS)
        tf32 = true;
      if (notes[j] == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC) nondet = true;
    }
    int64_t gid = -1;
    cudnnBackendGetAttribute(eng, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                             CUDNN_TYPE_INT64, 1, &cnt, &gid);
    cudnnBackendDestroyDescriptor(eng);

    if (tf32 || nondet) {
      cudnnBackendDestroyDescriptor(plan);
      continue;
    }
    // Constrain forward to the validated FP32 engines (28 and 1)
    // so pre-ReLU activations never flip sign across deep networks.
    if (mode == 0 && gid != 28 && gid != 1) {
      cudnnBackendDestroyDescriptor(plan);
      continue;
    }
    // On 1x1 data gradients, use engines 1 and 2 so linear
    // bottleneck BN bias cancellation matches PyTorch.
    if (mode == 1 && wd[2] == 1 && wd[3] == 1 && gid != 1 && gid != 2) {
      cudnnBackendDestroyDescriptor(plan);
      continue;
    }
    max_ws = std::max(max_ws, wsz);
    candidates.emplace_back(plan, wsz);
    if (candidates.size() >= 12) break;
  }

  if (!candidates.empty()) {
    Scratch scratch(x, static_cast<size_t>(max_ws));
    void *ws_ptr = scratch.get();
    void *ptrs[3] = {F(x), F(w), F(y)};
    int64_t uids[3] = {'x', 'w', 'y'};
    cudnnBackendDescriptor_t vp = nullptr;
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                                     &vp));
    DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                 CUDNN_TYPE_VOID_PTR, 3, ptrs));
    DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                 CUDNN_TYPE_INT64, 3, uids));
    if (max_ws > 0) {
      DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                   CUDNN_TYPE_VOID_PTR, 1, &ws_ptr));
    }
    DNN(cudnnBackendFinalize(vp));

    thread_local bool fp32_clock_warmed = false;
    if (!fp32_clock_warmed) {
      for (int w_rep = 0; w_rep < 12; ++w_rep) {
        cudnnBackendExecute(h, candidates[0].first, vp);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      fp32_clock_warmed = true;
    }

    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_a));
    CUDA_CHECK(cudaEventCreate(&ev_b));
    int best_idx = -1;
    float best_ms = 1e30f;
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (cudnnBackendExecute(h, candidates[i].first, vp) !=
          CUDNN_STATUS_SUCCESS) {
        continue;
      }
      DNN(cudnnBackendExecute(h, candidates[i].first, vp));
      CUDA_CHECK(cudaEventRecord(ev_a, st));
      for (int r = 0; r < 8; ++r) {
        DNN(cudnnBackendExecute(h, candidates[i].first, vp));
      }
      CUDA_CHECK(cudaEventRecord(ev_b, st));
      CUDA_CHECK(cudaEventSynchronize(ev_b));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_a, ev_b));
      if (ms < best_ms) {
        best_ms = ms;
        best_idx = i;
      }
    }
    CUDA_CHECK(cudaEventDestroy(ev_a));
    CUDA_CHECK(cudaEventDestroy(ev_b));
    cudnnBackendDestroyDescriptor(vp);

    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (i == best_idx) {
        entry.plan = candidates[i].first;
        entry.ws_size = candidates[i].second;
        entry.valid = true;
      } else {
        cudnnBackendDestroyDescriptor(candidates[i].first);
      }
    }
  }

  for (auto &c : cfgs) cudnnBackendDestroyDescriptor(c);
  cudnnBackendDestroyDescriptor(heur);
  cudnnBackendDestroyDescriptor(og);
  cudnnBackendDestroyDescriptor(op);
  cudnnBackendDestroyDescriptor(cdesc);
  cudnnBackendDestroyDescriptor(tx);
  cudnnBackendDestroyDescriptor(tw);
  cudnnBackendDestroyDescriptor(ty);
  return entry;
}

void ExecuteV9Plan(cudnnHandle_t h, const V9PlanEntry &entry, const T &x,
                   const T &w, const T &y) {
  Scratch scratch(x, static_cast<size_t>(entry.ws_size));
  void *ws_ptr = scratch.get();
  void *ptrs[3] = {F(x), F(w), F(y)};
  int64_t uids[3] = {'x', 'w', 'y'};
  cudnnBackendDescriptor_t vp = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &vp));
  DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                               CUDNN_TYPE_VOID_PTR, 3, ptrs));
  DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                               CUDNN_TYPE_INT64, 3, uids));
  if (entry.ws_size > 0) {
    DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                 CUDNN_TYPE_VOID_PTR, 1, &ws_ptr));
  }
  DNN(cudnnBackendFinalize(vp));
  DNN(cudnnBackendExecute(h, entry.plan, vp));
  cudnnBackendDestroyDescriptor(vp);
}

template <typename TDst, typename TSrc>
__global__ void NchwToNhwcCastKernel(const TSrc *__restrict__ in,
                                     TDst *__restrict__ out, int N, int C,
                                     int S) {
  const int64_t total = int64_t(N) * C * S;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % C);
  const int64_t ns = idx / C;
  const int s = static_cast<int>(ns % S);
  const int n = static_cast<int>(ns / S);
  out[idx] = CastElem<TDst>(in[(int64_t(n) * C + c) * S + s]);
}

template <typename TDst, typename TSrc>
__global__ void NhwcToNchwCastKernel(const TSrc *__restrict__ in,
                                     TDst *__restrict__ out, int N, int C,
                                     int S) {
  const int64_t total = int64_t(N) * C * S;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int s = static_cast<int>(idx % S);
  const int64_t nc = idx / S;
  const int c = static_cast<int>(nc % C);
  const int n = static_cast<int>(nc / C);
  out[idx] = CastElem<TDst>(in[(int64_t(n) * S + s) * C + c]);
}

// Fast shared-memory tiled transpose for 3x3 filters: [Co, Ci, 9] <-> [Co, 9,
// Ci]
template <typename TDst, typename TSrc>
__global__ void Filter3x3NchwToNhwcKernel(const TSrc *__restrict__ in,
                                          TDst *__restrict__ out, int Co,
                                          int Ci) {
  __shared__ TSrc tile[32][9];
  const int co = blockIdx.y;
  const int ci0 = blockIdx.x * 32;
  const int tid = threadIdx.x;  // 288 threads = 32 * 9
  const int lc = tid / 9;
  const int k = tid - lc * 9;
  const int ci = ci0 + lc;
  if (ci < Ci) {
    tile[lc][k] = in[(size_t(co) * Ci + ci) * 9 + k];
  }
  __syncthreads();
  const int ok = tid >> 5;
  const int olc = tid & 31;
  const int oci = ci0 + olc;
  if (oci < Ci) {
    out[(size_t(co) * 9 + ok) * Ci + oci] = CastElem<TDst>(tile[olc][ok]);
  }
}

template <typename TDst, typename TSrc>
__global__ void Filter3x3NhwcToNchwKernel(const TSrc *__restrict__ in,
                                          TDst *__restrict__ out, int Co,
                                          int Ci) {
  __shared__ TSrc tile[9][33];
  const int co = blockIdx.y;
  const int ci0 = blockIdx.x * 32;
  const int tid = threadIdx.x;  // 288 threads
  const int ik = tid >> 5;
  const int ilc = tid & 31;
  const int ici = ci0 + ilc;
  if (ici < Ci) {
    tile[ik][ilc] = in[(size_t(co) * 9 + ik) * Ci + ici];
  }
  __syncthreads();
  const int olc = tid / 9;
  const int ok = tid - olc * 9;
  const int oci = ci0 + olc;
  if (oci < Ci) {
    out[(size_t(co) * Ci + oci) * 9 + ok] = CastElem<TDst>(tile[ok][olc]);
  }
}

template <typename T16>
void LaunchFilterToNhwc(const T16 *in, T16 *out, int Co, int Ci, int kh, int kw,
                        cudaStream_t st) {
  if (kh == 3 && kw == 3) {
    dim3 grid(DivUp(Ci, 32), Co);
    Filter3x3NchwToNhwcKernel<T16, T16><<<grid, 288, 0, st>>>(in, out, Co, Ci);
  } else {
    const int64_t numel = int64_t(Co) * Ci * kh * kw;
    NchwToNhwcCastKernel<T16, T16>
        <<<DivUp(numel, kThreads), kThreads, 0, st>>>(in, out, Co, Ci, kh * kw);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename TSrc>
void LaunchFilterToNchwFp32(const TSrc *in, float *out, int Co, int Ci, int kh,
                            int kw, cudaStream_t st) {
  if (kh == 3 && kw == 3) {
    dim3 grid(DivUp(Ci, 32), Co);
    Filter3x3NhwcToNchwKernel<float, TSrc>
        <<<grid, 288, 0, st>>>(in, out, Co, Ci);
  } else {
    const int64_t numel = int64_t(Co) * Ci * kh * kw;
    NhwcToNchwCastKernel<float, TSrc>
        <<<DivUp(numel, kThreads), kThreads, 0, st>>>(in, out, Co, Ci, kh * kw);
  }
  CUDA_CHECK(cudaGetLastError());
}

T CastConvFilterNhwc(T w, DataType dtype) {
  const auto &dims = w->Dims();
  auto packed = std::make_shared<Tensor>(dims, dtype, w->GetDevice());
  packed->set_nhwc(true);
  const dim3 grid(DivUp(dims[1], 32), dims[0]);
  if (dtype == DataType::kBFLOAT16) {
    Filter3x3NchwToNhwcKernel<__nv_bfloat16, float>
        <<<grid, 288, 0, Stream(w)>>>(
            F(w), static_cast<__nv_bfloat16 *>(packed->DataPtr()), dims[0],
            dims[1]);
  } else {
    Filter3x3NchwToNhwcKernel<__half, float><<<grid, 288, 0, Stream(w)>>>(
        F(w), static_cast<__half *>(packed->DataPtr()), dims[0], dims[1]);
  }
  CUDA_CHECK(cudaGetLastError());
  return packed;
}

// Convert logical NCHW dimensions to physical NCHW storage when a backend
// rejects an NHWC convolution plan.
T NchwFloat(T x) {
  if (!x->is_nhwc()) return std::make_shared<Tensor>(x->To(DataType::kFLOAT32));
  const auto &d = x->Dims();
  auto out = Make(x, d);
  auto convert = [&](const auto *src) {
    LaunchFilterToNchwFp32(src, F(out), d[0], d[1], d[2], d[3], Stream(x));
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    convert(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
  else if (x->Dtype() == DataType::kFLOAT16)
    convert(static_cast<const __half *>(x->DataPtr()));
  else
    convert(F(x));
  return out;
}

// The CIFAR stem needs only 27 values per pixel. One warp spans one
// image row. Exchange columns with neighboring lanes and pad the reduction
// dimension once to 32 instead of widening all nine RGB taps to eight.
template <typename T16>
__global__ void RgbPatches(const T16 *__restrict__ x, T16 *__restrict__ patches,
                           int pixels) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / 32 % 32,
            col = i % 32;
  const T16 *img = x + (i / 1024) * 3072;
#pragma unroll
  for (int ch = 0; ch < 3; ch++) {
#pragma unroll
    for (int dy = 0; dy < 3; dy++) {
      int y = row - 1 + dy, off = (ch * 9 + dy * 3) * pixels + i;
      T16 z = CastElem<T16>(0.f);
      T16 v = static_cast<unsigned>(y) < 32 ? img[ch * 1024 + y * 32 + col] : z;
      T16 left = __shfl_up_sync(0xffffffff, v, 1);
      T16 right = __shfl_down_sync(0xffffffff, v, 1);
      patches[off] = col ? left : z;
      patches[off + pixels] = v;
      patches[off + 2 * pixels] = col < 31 ? right : z;
    }
  }
#pragma unroll
  for (int j = 27; j < 32; j++) patches[j * pixels + i] = CastElem<T16>(0.f);
}

template <typename U, bool Pad>
__global__ void RgbFilter(const U *__restrict__ src, U *__restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int t = i % 32, row = i / 32;
  if constexpr (Pad)
    dst[i] = t < 27 ? src[row * 27 + t] : CastElem<U>(0.f);
  else if (t < 27)
    dst[row * 27 + t] = src[i];
}

bool UseRgbColumns(const T &x, const T &w, int stride, int pad, int groups) {
  const auto &a = x->Dims();
  const auto &b = w->Dims();
  return !x->is_nhwc() && !w->is_nhwc() && groups == 1 && stride == 1 &&
         pad == 1 && a[1] == 3 && a[2] == 32 && a[3] == 32 && a[0] >= 16 &&
         a[0] <= 256 && b[2] == 3 && b[3] == 3 && (b[0] == 32 || b[0] == 64);
}

// Patches are [32, pixels]. Products use cuBLAS column-major notation.
template <bool Grad>
void RgbProduct(const T &x, const T &w, const T &y, int n, int c,
                cudaStream_t st) {
  int pixels = n * 1024;
  Scratch columns(x, size_t(32) * pixels * 2);
  Scratch filter(x, size_t(c) * 32 * (Grad ? 4 : 2));
  auto launch = [&](const auto *ptr, cudaDataType_t type) {
    using T16 = std::remove_const_t<std::remove_pointer_t<decltype(ptr)>>;
    RgbPatches<<<pixels / kThreads, kThreads, 0, st>>>(
        ptr, static_cast<T16 *>(columns.get()), pixels);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (Grad) {
      MultiplyAmp(x, st, CUBLAS_OP_T, CUBLAS_OP_T, 32, c, pixels, columns.get(),
                  y->DataPtr(), filter.get(), type, CUDA_R_32F);
      RgbFilter<float, false>
          <<<c * 32 / kThreads, kThreads, 0, st>>>(filter.fget(), F(w));
      CUDA_CHECK(cudaGetLastError());
    } else {
      RgbFilter<T16, true><<<c * 32 / kThreads, kThreads, 0, st>>>(
          static_cast<const T16 *>(w->DataPtr()),
          static_cast<T16 *>(filter.get()));
      CUDA_CHECK(cudaGetLastError());
      MultiplyAmp(x, st, CUBLAS_OP_T, CUBLAS_OP_T, c, pixels, 32, filter.get(),
                  columns.get(), y->DataPtr(), type, type);
    }
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()), CUDA_R_16BF);
  else
    launch(static_cast<const __half *>(x->DataPtr()), CUDA_R_16F);
}

// Stem C=3 -> C=8 NHWC padding (128-bit store per pixel) for Tensor Core
// alignment
template <typename T16>
__global__ void PadC3NchwToC8NhwcKernel(const T16 *__restrict__ in,
                                        T16 *__restrict__ out, int N, int S) {
  const int64_t total = int64_t(N) * S;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int n = static_cast<int>(idx / S);
  const int s = static_cast<int>(idx - int64_t(n) * S);
  const T16 *base = in + int64_t(n) * 3 * S + s;
  T16 vals[8];
  vals[0] = base[0];
  vals[1] = base[S];
  vals[2] = base[2 * S];
  const T16 z = CastElem<T16>(0.f);
  vals[3] = z;
  vals[4] = z;
  vals[5] = z;
  vals[6] = z;
  vals[7] = z;
  reinterpret_cast<uint4 *>(out)[idx] = *reinterpret_cast<const uint4 *>(vals);
}

template <typename T16>
__global__ void UnpadC8NhwcToC3NchwKernel(const T16 *__restrict__ in,
                                          T16 *__restrict__ out, int N, int S) {
  const int64_t total = int64_t(N) * S;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int n = static_cast<int>(idx / S);
  const int s = static_cast<int>(idx - int64_t(n) * S);
  const uint4 v = reinterpret_cast<const uint4 *>(in)[idx];
  const T16 *vals = reinterpret_cast<const T16 *>(&v);
  T16 *base = out + int64_t(n) * 3 * S + s;
  base[0] = vals[0];
  base[S] = vals[1];
  base[2 * S] = vals[2];
}

template <typename T16>
__global__ void PadFilterC3ToC8NhwcKernel(const T16 *__restrict__ in,
                                          T16 *__restrict__ out, int Co,
                                          int K) {
  const int64_t total = int64_t(Co) * K;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int co = static_cast<int>(idx / K);
  const int k = static_cast<int>(idx - int64_t(co) * K);
  const T16 *base = in + int64_t(co) * 3 * K + k;
  T16 vals[8];
  vals[0] = base[0];
  vals[1] = base[K];
  vals[2] = base[2 * K];
  const T16 z = CastElem<T16>(0.f);
  vals[3] = z;
  vals[4] = z;
  vals[5] = z;
  vals[6] = z;
  vals[7] = z;
  reinterpret_cast<uint4 *>(out)[idx] = *reinterpret_cast<const uint4 *>(vals);
}

template <typename TSrc>
__global__ void UnpadFilterC8NhwcToC3NchwKernel(const TSrc *__restrict__ in,
                                                float *__restrict__ out, int Co,
                                                int K) {
  const int64_t total = int64_t(Co) * 3 * K;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = static_cast<int>(idx % K);
  const int rem = static_cast<int>(idx / K);
  const int c = rem % 3;
  const int co = rem / 3;
  out[idx] = CastElem<float>(in[(int64_t(co) * K + k) * 8 + c]);
}

// Fast 128-bit NHWC stride-2 subsampling & scatter for 1x1 s=2 skip convs
template <typename T16>
__global__ void SubsampleNhwcS2Vec8Kernel(const T16 *__restrict__ src,
                                          T16 *__restrict__ dst, int N, int C8,
                                          int H, int W, int Oh, int Ow) {
  const int64_t total = int64_t(N) * Oh * Ow * C8;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c8 = static_cast<int>(idx % C8);
  int64_t rem = idx / C8;
  const int ox = static_cast<int>(rem % Ow);
  rem /= Ow;
  const int oy = static_cast<int>(rem % Oh);
  const int n = static_cast<int>(rem / Oh);
  const int64_t src_idx = (((int64_t(n) * H + oy * 2) * W + ox * 2) * C8) + c8;
  reinterpret_cast<uint4 *>(dst)[idx] =
      reinterpret_cast<const uint4 *>(src)[src_idx];
}

template <typename T16>
__global__ void ScatterNhwcS2Vec8Kernel(const T16 *__restrict__ src,
                                        T16 *__restrict__ dst, int N, int C8,
                                        int H, int W, int Oh, int Ow) {
  const int64_t total = int64_t(N) * H * W * C8;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c8 = static_cast<int>(idx % C8);
  int64_t rem = idx / C8;
  const int ix = static_cast<int>(rem % W);
  rem /= W;
  const int iy = static_cast<int>(rem % H);
  const int n = static_cast<int>(rem / H);
  const int oy = iy >> 1, ox = ix >> 1;
  if (((iy | ix) & 1) == 0 && oy < Oh && ox < Ow) {
    const int64_t src_idx = (((int64_t(n) * Oh + oy) * Ow + ox) * C8) + c8;
    reinterpret_cast<uint4 *>(dst)[idx] =
        reinterpret_cast<const uint4 *>(src)[src_idx];
  } else {
    reinterpret_cast<uint4 *>(dst)[idx] = make_uint4(0, 0, 0, 0);
  }
}

template <typename T16>
__global__ void AddBiasNhwcLow16Kernel(T16 *__restrict__ y,
                                       const T16 *__restrict__ bias,
                                       int64_t total, int C) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % C);
  y[idx] = CastElem<T16>(CastElem<float>(y[idx]) + CastElem<float>(bias[c]));
}

template <typename T16>
__global__ void BiasGradNhwcLow16Kernel(const T16 *__restrict__ dy,
                                        float *__restrict__ db, int M, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float sum = 0.f;
  for (int m = 0; m < M; ++m) sum += CastElem<float>(dy[int64_t(m) * C + c]);
  db[c] = sum;
}

cudnnBackendDescriptor_t MakeV9TensorNhwc(int64_t uid, cudnnDataType_t dt,
                                          int64_t d0, int64_t d1, int64_t d2,
                                          int64_t d3) {
  cudnnBackendDescriptor_t t = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &t));
  int64_t al = 16;
  int64_t dims[4] = {d0, d1, d2, d3};
  int64_t str[4] = {d1 * d2 * d3, 1, d3 * d1, d1};
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DATA_TYPE,
                               CUDNN_TYPE_DATA_TYPE, 1, &dt));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DIMENSIONS,
                               CUDNN_TYPE_INT64, 4, dims));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
                               4, str));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64,
                               1, &uid));
  DNN(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                               CUDNN_TYPE_INT64, 1, &al));
  DNN(cudnnBackendFinalize(t));
  return t;
}

struct V9AmpPlanEntry {
  cudnnBackendDescriptor_t plan = nullptr;
  int64_t ws_size = 0;
  bool valid = false;
  bool attempted = false;
  bool dw_fp32 = false;
};

V9AmpPlanEntry &GetOrBuildV9AmpPlan(cudnnHandle_t h, int mode, int dt_code,
                                    const Shape &xd, const Shape &wd,
                                    const Shape &yd, int s, int p, void *x_ptr,
                                    void *w_ptr, void *y_ptr, cudaStream_t st,
                                    const T &x_ref) {
  using Key = std::array<int64_t, 14>;
  thread_local std::map<Key, V9AmpPlanEntry> cache;
  auto &entry = cache[Key{x_ref->GetDevice().index(), mode, dt_code, xd[0],
                          xd[1], xd[2], xd[3], wd[0], wd[2], wd[3], s, p, yd[2],
                          reinterpret_cast<int64_t>(h)}];
  if (entry.attempted) return entry;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return entry;
  }
  entry.attempted = true;

  const cudnnDataType_t io_dt =
      (dt_code == 0) ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_HALF;

  auto &pick = VisionTuning(
      x_ref->GetDevice().index())[{1, mode, dt_code, xd[0], xd[1], xd[2], xd[3],
                                   wd[0], wd[2], wd[3], s, p, yd[2]}];
  struct BuiltCand {
    int rank = -1;
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t ws_size = 0;
    bool dw_fp32 = false;
    float best_ms = 1e30f;
  };

  auto benchmark_variant = [&](bool dw_fp32,
                               bool restore = false) -> BuiltCand {
    BuiltCand result;
    result.dw_fp32 = dw_fp32;
    const cudnnDataType_t x_dt = io_dt;
    const cudnnDataType_t w_dt =
        (mode == 2 && dw_fp32) ? CUDNN_DATA_FLOAT : io_dt;
    const cudnnDataType_t y_dt = io_dt;

    auto tx = MakeV9TensorNhwc('x', x_dt, xd[0], xd[1], xd[2], xd[3]);
    auto tw = MakeV9TensorNhwc('w', w_dt, wd[0], wd[1], wd[2], wd[3]);
    auto ty = MakeV9TensorNhwc('y', y_dt, yd[0], yd[1], yd[2], yd[3]);

    cudnnBackendDescriptor_t cdesc = nullptr;
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR,
                                     &cdesc));
    cudnnDataType_t cdt = CUDNN_DATA_FLOAT;
    cudnnConvolutionMode_t cm = CUDNN_CROSS_CORRELATION;
    int64_t pad[2] = {p, p}, str[2] = {s, s}, dil[2] = {1, 1}, nd = 2;
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                                 CUDNN_TYPE_DATA_TYPE, 1, &cdt));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                                 CUDNN_TYPE_CONVOLUTION_MODE, 1, &cm));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                                 CUDNN_TYPE_INT64, 1, &nd));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                                 CUDNN_TYPE_INT64, 2, pad));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                                 CUDNN_TYPE_INT64, 2, pad));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                                 CUDNN_TYPE_INT64, 2, str));
    DNN(cudnnBackendSetAttribute(cdesc, CUDNN_ATTR_CONVOLUTION_DILATIONS,
                                 CUDNN_TYPE_INT64, 2, dil));
    DNN(cudnnBackendFinalize(cdesc));

    float alpha = 1.f, beta = 0.f;
    cudnnBackendDescriptor_t op = nullptr;
    if (mode == 0) {
      DNN(cudnnBackendCreateDescriptor(
          CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR, &op));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT,
          1, &alpha));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT,
          1, &beta));
    } else if (mode == 1) {
      DNN(cudnnBackendCreateDescriptor(
          CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR, &op));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
      DNN(cudnnBackendSetAttribute(op,
                                   CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, CUDNN_TYPE_FLOAT,
          1, &alpha));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA, CUDNN_TYPE_FLOAT,
          1, &beta));
    } else {
      DNN(cudnnBackendCreateDescriptor(
          CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR, &op));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tw));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cdesc));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA,
          CUDNN_TYPE_FLOAT, 1, &alpha));
      DNN(cudnnBackendSetAttribute(
          op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA,
          CUDNN_TYPE_FLOAT, 1, &beta));
    }
    DNN(cudnnBackendFinalize(op));

    cudnnBackendDescriptor_t og = nullptr;
    DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                     &og));
    DNN(cudnnBackendSetAttribute(og, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                 CUDNN_TYPE_HANDLE, 1, &h));
    DNN(cudnnBackendSetAttribute(og, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op));
    if (cudnnBackendFinalize(og) != CUDNN_STATUS_SUCCESS) {
      cudnnBackendDestroyDescriptor(og);
      cudnnBackendDestroyDescriptor(op);
      cudnnBackendDestroyDescriptor(cdesc);
      cudnnBackendDestroyDescriptor(tx);
      cudnnBackendDestroyDescriptor(tw);
      cudnnBackendDestroyDescriptor(ty);
      return result;
    }

    constexpr int64_t kMaxWs = 256LL * 1024 * 1024;
    std::vector<std::pair<cudnnBackendDescriptor_t, int64_t>> candidates;
    int64_t max_ws = 0;

    for (cudnnBackendHeurMode_t hm : {CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_A}) {
      cudnnBackendDescriptor_t heur = nullptr;
      DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR,
                                       &heur));
      DNN(cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &og));
      DNN(cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_MODE,
                                   CUDNN_TYPE_HEUR_MODE, 1, &hm));
      if (cudnnBackendFinalize(heur) != CUDNN_STATUS_SUCCESS) {
        cudnnBackendDestroyDescriptor(heur);
        continue;
      }
      int64_t ncfg = 0;
      DNN(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &ncfg,
                                   nullptr));
      const int64_t cap_cfg = std::min<int64_t>(ncfg, 20);
      std::vector<cudnnBackendDescriptor_t> cfgs(cap_cfg, nullptr);
      for (auto &c : cfgs)
        DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                                         &c));
      int64_t got = 0;
      DNN(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                   CUDNN_TYPE_BACKEND_DESCRIPTOR, cap_cfg, &got,
                                   cfgs.data()));
      int added_mode = 0;
      for (int64_t i = 0; i < got && added_mode < 16 && candidates.size() < 32;
           ++i) {
        cudnnBackendDescriptor_t plan = nullptr;
        DNN(cudnnBackendCreateDescriptor(
            CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan));
        DNN(cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                                     CUDNN_TYPE_HANDLE, 1, &h));
        DNN(cudnnBackendSetAttribute(
            plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfgs[i]));
        if (cudnnBackendFinalize(plan) != CUDNN_STATUS_SUCCESS) {
          cudnnBackendDestroyDescriptor(plan);
          continue;
        }
        int64_t wsz = 0, cnt = 0;
        DNN(cudnnBackendGetAttribute(plan,
                                     CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                     CUDNN_TYPE_INT64, 1, &cnt, &wsz));
        if (wsz > kMaxWs) {
          cudnnBackendDestroyDescriptor(plan);
          continue;
        }
        max_ws = std::max(max_ws, wsz);
        candidates.emplace_back(plan, wsz);
        ++added_mode;
      }
      for (auto &c : cfgs) cudnnBackendDestroyDescriptor(c);
      cudnnBackendDestroyDescriptor(heur);
    }

    if (restore) {
      // Reconstruct from the current library's validated candidates. A stale
      // or out-of-range hint simply triggers normal tuning below.
      for (int i = 0; i < int(candidates.size()); ++i) {
        if (i == pick.rank && candidates[i].second == pick.workspace) {
          result.rank = i;
          result.plan = candidates[i].first;
          result.ws_size = candidates[i].second;
        } else
          cudnnBackendDestroyDescriptor(candidates[i].first);
      }
    } else if (!candidates.empty()) {
      Scratch scratch(x_ref, static_cast<size_t>(max_ws));
      void *ws_ptr = scratch.get();
      void *ptrs[3] = {x_ptr, w_ptr, y_ptr};
      int64_t uids[3] = {'x', 'w', 'y'};
      cudnnBackendDescriptor_t vp = nullptr;
      DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                                       &vp));
      DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                   CUDNN_TYPE_VOID_PTR, 3, ptrs));
      DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                   CUDNN_TYPE_INT64, 3, uids));
      if (max_ws > 0) {
        DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                     CUDNN_TYPE_VOID_PTR, 1, &ws_ptr));
      }
      DNN(cudnnBackendFinalize(vp));

      // Warm up GPU boost clock once per process before autotuning
      thread_local bool clock_warmed = false;
      if (!clock_warmed) {
        for (int w_rep = 0; w_rep < 16; ++w_rep) {
          cudnnBackendExecute(h, candidates[0].first, vp);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        clock_warmed = true;
      }

      cudaEvent_t ev_a = nullptr, ev_b = nullptr;
      CUDA_CHECK(cudaEventCreate(&ev_a));
      CUDA_CHECK(cudaEventCreate(&ev_b));
      int best_idx = -1;
      float best_ms = 1e30f;
      for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        if (cudnnBackendExecute(h, candidates[i].first, vp) !=
            CUDNN_STATUS_SUCCESS) {
          continue;
        }
        DNN(cudnnBackendExecute(h, candidates[i].first, vp));
        CUDA_CHECK(cudaEventRecord(ev_a, st));
        for (int r = 0; r < 10; ++r) {
          DNN(cudnnBackendExecute(h, candidates[i].first, vp));
        }
        CUDA_CHECK(cudaEventRecord(ev_b, st));
        CUDA_CHECK(cudaEventSynchronize(ev_b));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_a, ev_b));
        if (ms < best_ms) {
          best_ms = ms;
          best_idx = i;
        }
      }
      CUDA_CHECK(cudaEventDestroy(ev_a));
      CUDA_CHECK(cudaEventDestroy(ev_b));
      cudnnBackendDestroyDescriptor(vp);

      for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        if (i == best_idx) {
          result.rank = i;
          result.plan = candidates[i].first;
          result.ws_size = candidates[i].second;
          result.best_ms = best_ms;
        } else {
          cudnnBackendDestroyDescriptor(candidates[i].first);
        }
      }
    }

    cudnnBackendDestroyDescriptor(og);
    cudnnBackendDestroyDescriptor(op);
    cudnnBackendDestroyDescriptor(cdesc);
    cudnnBackendDestroyDescriptor(tx);
    cudnnBackendDestroyDescriptor(tw);
    cudnnBackendDestroyDescriptor(ty);
    return result;
  };

  BuiltCand best;
  if (pick.rank >= 0 && (mode == 2 || !pick.wide))
    best = benchmark_variant(pick.wide, true);
  if (!best.plan) {
    // FP16 loss scaling can overflow a low precision filter gradient.
    // Prefer a FP32 result for it. BF16 can use either candidate.
    if (mode == 2) best = benchmark_variant(true);
    if (!best.plan || (mode == 2 && dt_code == 0)) {
      auto low = benchmark_variant(false);
      if (low.plan && (!best.plan || low.best_ms < best.best_ms))
        std::swap(best, low);
      if (low.plan) cudnnBackendDestroyDescriptor(low.plan);
    }
  }
  if (best.plan) {
    entry.plan = best.plan;
    entry.ws_size = best.ws_size;
    entry.dw_fp32 = best.dw_fp32;
    entry.valid = true;
    pick = {best.rank, best.ws_size, best.dw_fp32};
  }
  return entry;
}

void ExecuteV9AmpPlanWithWs(cudnnHandle_t h, const V9AmpPlanEntry &entry,
                            void *ws_ptr, void *x_ptr, void *w_ptr,
                            void *y_ptr) {
  void *ptrs[3] = {x_ptr, w_ptr, y_ptr};
  int64_t uids[3] = {'x', 'w', 'y'};
  cudnnBackendDescriptor_t vp = nullptr;
  DNN(cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &vp));
  DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                               CUDNN_TYPE_VOID_PTR, 3, ptrs));
  DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                               CUDNN_TYPE_INT64, 3, uids));
  if (entry.ws_size > 0) {
    DNN(cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                 CUDNN_TYPE_VOID_PTR, 1, &ws_ptr));
  }
  DNN(cudnnBackendFinalize(vp));
  DNN(cudnnBackendExecute(h, entry.plan, vp));
  cudnnBackendDestroyDescriptor(vp);
}

void ExecuteV9AmpPlan(cudnnHandle_t h, const V9AmpPlanEntry &entry,
                      const T &x_ref, void *x_ptr, void *w_ptr, void *y_ptr) {
  Scratch scratch(x_ref, static_cast<size_t>(entry.ws_size));
  ExecuteV9AmpPlanWithWs(h, entry, scratch.get(), x_ptr, w_ptr, y_ptr);
}

// ============================================================================
// cuDNN v7 ConvPlan (fallback for small N / groups > 1 / bias) and BnPlan Cache
// ============================================================================

struct ConvPlan {
  Image input, output, channel;
  Filter filter;
  Conv conv;
  Shape y;
  size_t forward = 0, data = 0, weight = 0;
  cudnnConvolutionFwdAlgo_t fwd =
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  cudnnConvolutionBwdDataAlgo_t bwd = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  cudnnConvolutionBwdFilterAlgo_t filter_algo =
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;

  ConvPlan(cudnnHandle_t h, const Shape &x, const Shape &w, int stride, int pad,
           int groups) {
    SetImage(input, x);
    SetImage(channel, {1, w[0], 1, 1});
    DNN(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                   w[0], w[1], w[2], w[3]));
    DNN(cudnnSetConvolution2dDescriptor(conv, pad, pad, stride, stride, 1, 1,
                                        CUDNN_CROSS_CORRELATION,
                                        CUDNN_DATA_FLOAT));
    DNN(cudnnSetConvolutionGroupCount(conv, groups));
    DNN(cudnnSetConvolutionMathType(conv, CUDNN_FMA_MATH));
    int n, c, oh, ow;
    DNN(cudnnGetConvolution2dForwardOutputDim(conv, input, filter, &n, &c, &oh,
                                              &ow));
    y = {n, c, oh, ow};
    SetImage(output, y);

    if (cudnnGetConvolutionForwardWorkspaceSize(h, input, filter, conv, output,
                                                fwd, &forward) !=
        CUDNN_STATUS_SUCCESS) {
      fwd = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
      DNN(cudnnGetConvolutionForwardWorkspaceSize(h, input, filter, conv,
                                                  output, fwd, &forward));
    }
    DNN(cudnnGetConvolutionBackwardDataWorkspaceSize(h, filter, output, conv,
                                                     input, bwd, &data));
    DNN(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        h, input, output, conv, filter, filter_algo, &weight));
  }
};

ConvPlan &Plan(cudnnHandle_t h, const T &x, const T &w, int s, int p, int g) {
  const auto &a = x->Dims(), &b = w->Dims();
  CHECK_EQ(a.size(), 4);
  CHECK_EQ(b.size(), 4);
  CHECK_EQ(a[1], b[1] * g);
  using Key = std::array<int64_t, 12>;
  thread_local std::map<Key, ConvPlan> cache;
  return cache
      .try_emplace(Key{x->GetDevice().index(), a[0], a[1], a[2], a[3], b[0],
                       b[1], b[2], b[3], s, p, g},
                   h, a, b, s, p, g)
      .first->second;
}

struct BnPlan {
  Image img, ch;
  explicit BnPlan(const Shape &s) {
    SetImage(img, s);
    SetImage(ch, {1, s[1], 1, 1});
  }
};

BnPlan &GetBnPlan(const T &x) {
  const auto &s = x->Dims();
  using Key = std::array<int64_t, 5>;
  thread_local std::map<Key, BnPlan> cache;
  return cache
      .try_emplace(Key{x->GetDevice().index(), s[0], s[1], s[2], s[3]}, s)
      .first->second;
}

// ============================================================================
// Conv2dForward Dispatch
// ============================================================================

T Conv2dForward(T x, T w, T bias, int s, int p, int g) {
  CHECK(x->Dtype() != DataType::kFLOAT32 || (!x->is_nhwc() && !w->is_nhwc()));
  AlignVisionRead(x);
  AlignVisionRead(w);
  const auto &img = x->Dims();
  const auto &flt = w->Dims();
  CHECK_EQ(img.size(), 4);
  CHECK_EQ(flt.size(), 4);
  const int N = static_cast<int>(img[0]), Ci = static_cast<int>(img[1]),
            H = static_cast<int>(img[2]), W = static_cast<int>(img[3]);
  const int Co = static_cast<int>(flt[0]), kh = static_cast<int>(flt[2]),
            kw = static_cast<int>(flt[3]);
  CHECK_EQ(Ci, static_cast<int>(flt[1]) * g);
  const int Oh = (H + 2 * p - kh) / s + 1;
  const int Ow = (W + 2 * p - kw) / s + 1;
  cudaStream_t st = Stream(x);

  // NHWC mixed-precision forward.
  if (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) {
    const bool is_bf16 = (x->Dtype() == DataType::kBFLOAT16);
    const int dt_code = is_bf16 ? 0 : 1;
    const cudaDataType_t c_dt = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    const Shape yd = {N, Co, Oh, Ow};

    // (1) NHWC Depthwise 3x3 (MobileNetV2): coalesced vertical-strip Vec2
    // kernel
    if (x->is_nhwc() && g == Ci && g == Co && kh == 3 && kw == 3 && p == 1 &&
        (s == 1 || s == 2) && (Ci % 2 == 0)) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      LaunchNhwcColumns<false>(x, w, bias, y, N, Ci, H, W, Oh, Ow, s, st);
      return y;
    }

    // (2) NHWC 1x1 Pointwise Conv (s=1 or s=2): ZERO-COPY cuBLAS Tensor Core
    // GEMM
    if (x->is_nhwc() && g == 1 && kh == 1 && kw == 1 && p == 0 &&
        (s == 1 || (s == 2 && (Ci % 8 == 0)))) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      const int M = N * Oh * Ow;
      const void *x_ptr = x->DataPtr();
      Scratch x_sub(x, (s == 2) ? size_t(M) * Ci * 2 : 0);
      if (s == 2) {
        const int C8 = Ci >> 3;
        if (is_bf16) {
          SubsampleNhwcS2Vec8Kernel<__nv_bfloat16>
              <<<DivUp(int64_t(M) * C8, kThreads), kThreads, 0, st>>>(
                  static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                  static_cast<__nv_bfloat16 *>(x_sub.get()), N, C8, H, W, Oh,
                  Ow);
        } else {
          SubsampleNhwcS2Vec8Kernel<__half>
              <<<DivUp(int64_t(M) * C8, kThreads), kThreads, 0, st>>>(
                  static_cast<const __half *>(x->DataPtr()),
                  static_cast<__half *>(x_sub.get()), N, C8, H, W, Oh, Ow);
        }
        CUDA_CHECK(cudaGetLastError());
        x_ptr = x_sub.get();
      }
      if (s != 1 || !TryMmaPointwise<false>(x, w, y, M, Ci, Co, st))
        MultiplyAmp(x, st, CUBLAS_OP_T, CUBLAS_OP_N, Co, M, Ci, w->DataPtr(),
                    x_ptr, y->DataPtr(), c_dt, c_dt);
      if (bias) {
        if (is_bf16) {
          AddBiasNhwcLow16Kernel<__nv_bfloat16>
              <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<__nv_bfloat16 *>(y->DataPtr()),
                  static_cast<const __nv_bfloat16 *>(bias->DataPtr()),
                  y->NumElements(), Co);
        } else {
          AddBiasNhwcLow16Kernel<__half>
              <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<__half *>(y->DataPtr()),
                  static_cast<const __half *>(bias->DataPtr()),
                  y->NumElements(), Co);
        }
        CUDA_CHECK(cudaGetLastError());
      }
      return y;
    }

    if (!bias && UseRgbColumns(x, w, s, p, g)) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      RgbProduct<false>(x, w, y, N, Co, st);
      return y;
    }

    // Pad a three-channel stem to eight channels.
    if (!x->is_nhwc() && g == 1 && Ci == 3 && Co >= 8 && (Co % 8 == 0) &&
        N >= 16) {
      const Shape xp_d = {N, 8, H, W};
      const Shape wp_d = {Co, 8, kh, kw};
      Scratch sx(x, size_t(N) * H * W * 8 * 2);
      Scratch sw(x, size_t(Co) * kh * kw * 8 * 2);
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      if (is_bf16) {
        PadC3NchwToC8NhwcKernel<__nv_bfloat16>
            <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                static_cast<__nv_bfloat16 *>(sx.get()), N, H * W);
        PadFilterC3ToC8NhwcKernel<__nv_bfloat16>
            <<<DivUp(int64_t(Co) * kh * kw, kThreads), kThreads, 0, st>>>(
                static_cast<const __nv_bfloat16 *>(w->DataPtr()),
                static_cast<__nv_bfloat16 *>(sw.get()), Co, kh * kw);
      } else {
        PadC3NchwToC8NhwcKernel<__half>
            <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                static_cast<const __half *>(x->DataPtr()),
                static_cast<__half *>(sx.get()), N, H * W);
        PadFilterC3ToC8NhwcKernel<__half>
            <<<DivUp(int64_t(Co) * kh * kw, kThreads), kThreads, 0, st>>>(
                static_cast<const __half *>(w->DataPtr()),
                static_cast<__half *>(sw.get()), Co, kh * kw);
      }
      CUDA_CHECK(cudaGetLastError());
      auto h = GetHandle(x);
      auto &plan = GetOrBuildV9AmpPlan(h, 0, dt_code, xp_d, wp_d, yd, s, p,
                                       sx.get(), sw.get(), y->DataPtr(), st, x);
      if (plan.valid) {
        ExecuteV9AmpPlan(h, plan, x, sx.get(), sw.get(), y->DataPtr());
        if (bias) {
          if (is_bf16) {
            AddBiasNhwcLow16Kernel<__nv_bfloat16>
                <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                    static_cast<__nv_bfloat16 *>(y->DataPtr()),
                    static_cast<const __nv_bfloat16 *>(bias->DataPtr()),
                    y->NumElements(), Co);
          } else {
            AddBiasNhwcLow16Kernel<__half>
                <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                    static_cast<__half *>(y->DataPtr()),
                    static_cast<const __half *>(bias->DataPtr()),
                    y->NumElements(), Co);
          }
          CUDA_CHECK(cudaGetLastError());
        }
        return y;
      }
    }

    if (!bias && UseMmaConv(x, w, s, p, g)) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      LaunchMmaConv<false>(x, w, y, N, st);
      return y;
    }

    if (!bias && UseF4(x, w, s, p, g)) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      ConvolveF4<false>(x, w, y, N, Ci, H, st);
      return y;
    }

    // General NHWC convolution. Pack only operands in the wrong layout.

    if (g == 1 && Ci >= 8 && Co >= 8 && (Ci % 8 == 0) && (Co % 8 == 0) &&
        N >= 16) {
      auto y = std::make_shared<Tensor>(yd, x->Dtype(), x->GetDevice());
      y->set_nhwc(true);
      Scratch sx(x, x->is_nhwc() ? 0 : x->NumElements() * 2);
      void *x_ptr = x->DataPtr();
      if (!x->is_nhwc()) {
        if (is_bf16) {
          NchwToNhwcCastKernel<__nv_bfloat16, __nv_bfloat16>
              <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                  static_cast<__nv_bfloat16 *>(sx.get()), N, Ci, H * W);
        } else {
          NchwToNhwcCastKernel<__half, __half>
              <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<const __half *>(x->DataPtr()),
                  static_cast<__half *>(sx.get()), N, Ci, H * W);
        }
        CUDA_CHECK(cudaGetLastError());
        x_ptr = sx.get();
      }
      const bool need_w_trans = !w->is_nhwc() && (kh * kw > 1);
      Scratch sw(x, need_w_trans ? w->NumElements() * 2 : 0);
      void *w_ptr = w->DataPtr();
      if (need_w_trans) {
        if (is_bf16) {
          LaunchFilterToNhwc(static_cast<const __nv_bfloat16 *>(w->DataPtr()),
                             static_cast<__nv_bfloat16 *>(sw.get()), Co, Ci, kh,
                             kw, st);
        } else {
          LaunchFilterToNhwc(static_cast<const __half *>(w->DataPtr()),
                             static_cast<__half *>(sw.get()), Co, Ci, kh, kw,
                             st);
        }
        w_ptr = sw.get();
      }
      auto h = GetHandle(x);
      auto &plan = GetOrBuildV9AmpPlan(h, 0, dt_code, img, flt, yd, s, p, x_ptr,
                                       w_ptr, y->DataPtr(), st, x);
      if (plan.valid) {
        ExecuteV9AmpPlan(h, plan, x, x_ptr, w_ptr, y->DataPtr());
        if (bias) {
          if (is_bf16) {
            AddBiasNhwcLow16Kernel<__nv_bfloat16>
                <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                    static_cast<__nv_bfloat16 *>(y->DataPtr()),
                    static_cast<const __nv_bfloat16 *>(bias->DataPtr()),
                    y->NumElements(), Co);
          } else {
            AddBiasNhwcLow16Kernel<__half>
                <<<DivUp(y->NumElements(), kThreads), kThreads, 0, st>>>(
                    static_cast<__half *>(y->DataPtr()),
                    static_cast<const __half *>(bias->DataPtr()),
                    y->NumElements(), Co);
          }
          CUDA_CHECK(cudaGetLastError());
        }
        return y;
      }
    }

    auto x32 = NchwFloat(x);
    auto w32 = NchwFloat(w);
    T b32 =
        bias ? std::make_shared<Tensor>(bias->To(DataType::kFLOAT32)) : nullptr;
    return Conv2dForward(x32, w32, b32, s, p, g);
  }

  // NCHW depthwise convolution.
  if (g == Ci && g == Co && kh == 3 && kw == 3 && p == 1 &&
      (s == 1 || s == 2)) {
    auto y = Make(x, {N, Co, Oh, Ow});
    const int blocks = DivUp(y->NumElements(), kThreads);
    const float *bp = bias ? F(bias) : nullptr;
    if (H % s == 0 && W % (4 * s) == 0 && x->NumElements() <= INT32_MAX &&
        !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15)) {
      int tiles = y->NumElements() / 4;
      if (s == 2)
        DepthwiseRow4<false, 2><<<DivUp(tiles, kThreads), kThreads, 0, st>>>(
            F(x), F(w), bp, F(y), Ci, H, W, tiles);
      else
        DepthwiseRow4<false><<<DivUp(tiles, kThreads), kThreads, 0, st>>>(
            F(x), F(w), bp, F(y), Ci, H, W, tiles);
    } else if (s == 1) {
      DepthwiseFwd3x3Kernel<1><<<blocks, kThreads, 0, st>>>(
          F(x), F(w), bp, F(y), N, Ci, H, W, Oh, Ow);
    } else {
      DepthwiseFwd3x3Kernel<2><<<blocks, kThreads, 0, st>>>(
          F(x), F(w), bp, F(y), N, Ci, H, W, Oh, Ow);
    }
    CUDA_CHECK(cudaGetLastError());
    return y;
  }

  auto h = GetHandle(x);
  auto y = Make(x, {N, Co, Oh, Ow});
  if (g == 1 && s == 2 && kh == 1 && kw == 1 && p == 0 && !bias &&
      CanProject(x, w, y, N, Ci, Co, H, W, Ow)) {
    ProjectPointwise<true>(x, w, y, N, Ci, Co, Oh * Ow, st);
    return y;
  }
  if (g == 1 && s == 1 && kh == 1 && kw == 1 && p == 0 && !bias && N >= 16 &&
      TryPointwise<true>(x, w, y, Ci, Co, H * W, st))
    return y;
  if (g == 1 && kh == 3 && kw == 3 && p == 1 && !bias && H == W &&
      W == s * Ow && DirectConv(x, w, y, N, Ci, Co, Ow, s, st))
    return y;
  // Try the cached cuDNN backend plan before the general fallback.
  if (g == 1 && N >= 16) {
    auto &v9 = GetOrBuildV9Plan(h, 0, x, w, y, s, p, st);
    if (v9.valid) {
      ExecuteV9Plan(h, v9, x, w, y);
      if (bias) {
        auto &a = Plan(h, x, w, s, p, g);
        DNN(cudnnAddTensor(h, &kOne, a.channel, F(bias), &kOne, a.output,
                           F(y)));
      }
      return y;
    }
  }

  auto &a = Plan(h, x, w, s, p, g);
  Scratch scratch(x, a.forward);
  DNN(cudnnConvolutionForward(h, &kOne, a.input, F(x), a.filter, F(w), a.conv,
                              a.fwd, scratch.get(), a.forward, &kZero, a.output,
                              F(y)));
  if (bias)
    DNN(cudnnAddTensor(h, &kOne, a.channel, F(bias), &kOne, a.output, F(y)));
  return y;
}

// ============================================================================
// Conv2dBackward Dispatch
// ============================================================================

int DepthwiseSplits(const T &x) {
  int n = x->Dims()[0], c = x->Dims()[1];
  return std::min({n, 64, DivUp(x->NumElements() / c, 4096)});
}

template <bool Normalize>
void DepthwiseChunk(const T &x, const T &w, const T &dy, const T &dx, int s,
                    cudaStream_t st, float *part, int split, int start,
                    int count, BnParams params = {}, PostGrad post = {}) {
  const auto &shape = x->Dims();
  int N = shape[0], Ci = shape[1], H = shape[2], W = shape[3];
  auto launch = [&]<int S, int Side = 0>() {
    DepthwiseGradients<S, Normalize, Side>
        <<<dim3(count, split), kThreads, 0, st>>>(F(x), F(w), F(dy), F(dx),
                                                  part, N, Ci, H, W, split,
                                                  params, post, start);
  };
  auto run = [&]() {
    if constexpr (Normalize) {
      if (post.input) {
        if (H == 32)
          launch.template operator()<1, 32>();
        else
          launch.template operator()<1, 16>();
        return;
      }
    }
    if (s == 1)
      launch.template operator()<1>();
    else
      launch.template operator()<2>();
  };
  run();
  CUDA_CHECK(cudaGetLastError());
}

template <bool Normalize>
void LaunchDepthwiseGradients(const T &x, const T &w, const T &dy, const T &dx,
                              const T &dw, int s, cudaStream_t st,
                              BnParams params = {}) {
  int c = x->Dims()[1], split = DepthwiseSplits(x);
  Scratch part(x, size_t(split) * c * 9 * sizeof(float));
  DepthwiseChunk<Normalize>(x, w, dy, dx, s, st, part.fget(), split, 0, c,
                            params);
  ReduceSplits(part.fget(), F(dw), c * 9, split, st);
}

// Convolution gradients can enter from a conventional NCHW operator or a
// channels-last branch. The vector kernels require 16-byte aligned NHWC dy.
T NhwcConvGradient(const T &x, T dy, cudaStream_t st) {
  const auto dtype = x->Dtype();
  if (dy->is_nhwc()) {
    if (dy->Dtype() != dtype) return std::make_shared<Tensor>(dy->To(dtype));
    if (!(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15)) return dy;
    auto aligned = std::make_shared<Tensor>(dy->Dims(), dtype, x->GetDevice());
    aligned->set_nhwc(true);
    aligned->CopyFrom(dy);
    return aligned;
  }
  // A different 16-bit source format must be converted before the transpose.
  if (dy->Dtype() != DataType::kFLOAT32 && dy->Dtype() != dtype)
    dy = std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
  const auto &s = dy->Dims();
  auto out = std::make_shared<Tensor>(s, dtype, x->GetDevice());
  out->set_nhwc(true);
  auto launch = [&]<typename V>() {
    auto cast = [&]<typename Src>() {
      NchwToNhwcCastKernel<V, Src>
          <<<DivUp(dy->NumElements(), kThreads), kThreads, 0, st>>>(
              static_cast<const Src *>(dy->DataPtr()),
              static_cast<V *>(out->DataPtr()), s[0], s[1], s[2] * s[3]);
    };
    if (dy->Dtype() == DataType::kFLOAT32)
      cast.template operator()<float>();
    else
      cast.template operator()<V>();
  };
  if (dtype == DataType::kBFLOAT16)
    launch.template operator()<__nv_bfloat16>();
  else
    launch.template operator()<__half>();
  CUDA_CHECK(cudaGetLastError());
  return out;
}

// The two gradients consume the same immutable saved inputs. The join
// must precede any use of dW or release of the saved tensors.
template <class Filter, class Input>
void ConvGradients(const T &x, cudaStream_t stream, bool parallel,
                   const Filter &weight_gradient, const Input &input_gradient) {
  auto *branch =
      parallel ? ConvGradScope::Get(x->GetDevice(), stream) : nullptr;
  if (!branch) {
    input_gradient(stream);
    weight_gradient(stream);
    return;
  }
  branch->Enqueue(weight_gradient);
  input_gradient(stream);
  branch->Join();
}

// Only cache an operand when the corresponding dW path consumes that
// transform. A stride-one convolution with one-pixel padding preserves shape.
Ts Conv2dForwardSaveInput(T x, T w, int stride, int pad, int groups) {
  AlignVisionRead(x);
  AlignVisionRead(w);
  const auto &s = x->Dims();
  const auto &f = w->Dims();
  if (s.size() != 4 || f.size() != 4 || s[1] != f[1] ||
      x->GetDevice() != w->GetDevice() || x->Dtype() != w->Dtype() ||
      (x->Dtype() != DataType::kFLOAT16 && x->Dtype() != DataType::kBFLOAT16) ||
      !UseF4(x, w, stride, pad, groups) || !UseF4WeightGrad(x, s[2], s[1]))
    return {};
  auto y = std::make_shared<Tensor>(s, x->Dtype(), x->GetDevice());
  y->set_nhwc(true);
  auto tiles = ConvolveF4<false>(x, w, y, s[0], s[1], s[2], Stream(x));
  return {y, tiles};
}

Ts Conv2dBackwardSavedInput(T input_tiles, T w, T dy, bool nx, T prior) {
  if (prior &&
      (!nx || prior->Dtype() != w->Dtype() || !prior->is_nhwc() ||
       prior->Dims() != dy->Dims() || prior->GetDevice() != w->GetDevice() ||
       (reinterpret_cast<uintptr_t>(prior->DataPtr()) & 15)))
    return {};
  AlignVisionRead(w);
  auto st = Stream(w);
  dy = NhwcConvGradient(w, dy, st);
  const auto &s = dy->Dims();
  // The subsequent normalization consumes dx. Finish dW before producing it.
  auto dw = Make(w, w->Dims());
  WgradAmpF4(input_tiles, dy, dw, s[0], s[1], s[2], st);
  T dx;
  if (nx) {
    dx =
        prior ? prior : std::make_shared<Tensor>(s, w->Dtype(), w->GetDevice());
    dx->set_nhwc(true);
    if (prior)
      ConvolveF4<true, true>(dy, w, dx, s[0], s[1], s[2], st);
    else
      ConvolveF4<true>(dy, w, dx, s[0], s[1], s[2], st);
  }
  return {dx, dw, nullptr};
}

// Called only after UseBnMoments has checked the plane layout, alignment
// and power-of-two batch. No partial warps or partial channels are allowed.
bool UseChannelDepthwise(int n, int side) {
  return (side == 4 || side == 8) && n * side * side <= 8192;
}

template <class Fn>
void DispatchChannelDepthwise(int n, int side, Fn run) {
  DispatchSmallBn(n * side * side, [&](auto steps) {
    constexpr int count = decltype(steps)::value;
    // UseBnMoments caps n at 256. A 4x4 plane cannot have more than
    // eight elements per lane or supply a complete 32-element strip.
    if constexpr (count > 8) {
      CHECK_EQ(side, 8);
      run.template operator()<8, count>();
    } else if (side == 4) {
      run.template operator()<4, count>();
    } else {
      run.template operator()<8, count>();
    }
  });
}

int DepthwiseNormCount(T x, T w, int stride, int groups) {
  const auto &s = x->Dims();
  if (s.size() != 4 || s[1] != groups || groups % 8 || s[2] != s[3] ||
      (stride != 1 && stride != 2))
    return 0;
  const bool low =
      x->is_nhwc() &&
      (x->Dtype() == DataType::kFLOAT16 || x->Dtype() == DataType::kBFLOAT16) &&
      s[0] >= 16 && s[0] <= 256 &&
      (s[2] == 4 || s[2] == 8 || s[2] == 16 || s[2] == 32) &&
      x->NumElements() <= INT32_MAX &&
      !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) &&
      int64_t(DivUp(s[0] * s[3] / stride, 8)) * groups * 9 <= INT32_MAX;
  if ((!low && !(s[2] <= 32 && UseBnMoments(x))) ||
      w->Dims() != Shape{groups, 1, 3, 3} || w->Dtype() != DataType::kFLOAT32 ||
      w->is_nhwc() || x->GetDevice() != w->GetDevice())
    return 0;
  // The fast path handles both normalizations for complete image
  // strips, or a complete channel that fits in shared memory.
  if (stride != 1)
    return low && UseStripGrad(x) && s[0] * (s[2] / 2) % 8 == 0 ? 2 : 1;
  if (low) return s[0] * s[2] % 8 == 0 ? 2 : 1;
  if (UseChannelDepthwise(s[0], s[2])) return 2;
  return (s[2] == 32 || (s[2] == 16 && s[0] > 64)) ? 2 : 1;
}

// DepthwiseNormCount admits these complete strips. Both directions
// specialize on the output width so that address arithmetic is static.
template <class Launch>
void DispatchDepthwiseStrip(int width, int stride, const Launch &launch) {
  if (stride == 2) {
    if (width == 16)
      launch.template operator()<16, 2>();
    else if (width == 8)
      launch.template operator()<8, 2>();
    else {
      CHECK_EQ(width, 4);
      launch.template operator()<4, 2>();
    }
  } else if (width == 32)
    launch.template operator()<32, 1>();
  else if (width == 16)
    launch.template operator()<16, 1>();
  else if (width == 8)
    launch.template operator()<8, 1>();
  else {
    CHECK_EQ(width, 4);
    launch.template operator()<4, 1>();
  }
}

Ts BnDepthwiseNhwc(T x, T w, T scale, T bias, T rm, T rv, T counter, int stride,
                   double eps, float momentum, const Ts &post, double post_eps,
                   float post_momentum) {
  const auto &shape = x->Dims();
  int n = shape[0], c = shape[1], side = shape[2], width = side / stride;
  auto st = Stream(x);
  auto mean = Make(x, {c}), inv = Make(x, {c});
  auto y = std::make_shared<Tensor>(Shape{n, c, width, width}, x->Dtype(),
                                    x->GetDevice());
  y->set_nhwc(true);
  auto affine = Make(x, {2, c});
  const int splits = !post.empty() && UseColumnSums(x) ? n * width / 8 : 0;
  Scratch buf(x, size_t(splits) * c * sizeof(float2));
  Ts after;
  auto launch = [&](const auto *src) {
    using V = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
    LaunchNhwcMoments<V>(x, scale, bias, rm, rv, mean, inv,
                         static_cast<int64_t *>(counter->DataPtr()), F(affine),
                         F(affine) + c, c, n * side * side, eps, momentum, st,
                         true);
    auto run = [&]<int S>() {
      int blocks = DivUp(n * width * (c / 2), kThreads);
      DepthwiseNhwcColumns<V, S, false, int, true><<<blocks, kThreads, 0, st>>>(
          src, static_cast<const V *>(w->DataPtr()), nullptr,
          static_cast<V *>(y->DataPtr()), n, c / 2, side, side, width, width,
          F(affine));
    };
    auto *partial = static_cast<float2 *>(buf.get());
    if (splits) {
      DispatchDepthwiseStrip(width, stride, [&]<int Width, int S>() {
        DepthwiseNhwcMoments<V, S, Width * S>
            <<<dim3(DivUp(c, 32), splits), dim3(16, 8), 0, st>>>(
                src, static_cast<const V *>(w->DataPtr()),
                static_cast<V *>(y->DataPtr()), F(affine), partial, c);
      });
    } else if (stride == 1)
      run.template operator()<1>();
    else
      run.template operator()<2>();
    CUDA_CHECK(cudaGetLastError());
    if (!post.empty())
      after = BatchNorm2dForwardNhwcLow16<V, true>(
          y, post[0], post[1], post[2], post[3], post[4], true, post_eps,
          post_momentum, 6.f, nullptr, {partial, splits});
  };
  if (x->Dtype() == DataType::kBFLOAT16)
    launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
  else
    launch(static_cast<const __half *>(x->DataPtr()));
  if (post.empty()) return {y, mean, inv, affine};
  return {after[0], mean, inv, affine, y, after[1], after[2], after[3]};
}

Ts BnDepthwiseInput(T x, T w, T scale, T bias, T rm, T rv, T counter,
                    int stride, double eps, float momentum) {
  const auto &shape = x->Dims();
  int n = shape[0], c = shape[1], side = shape[2], width = side / stride;
  auto st = Stream(x);
  auto mean = Make(x, {c}), inv = Make(x, {c});
  auto y = Make(x, {n, c, width, width});
  if (n * side * side <= 8192) {
    const int shift = side == 4 ? 2 : side == 8 ? 3 : 4;
    DispatchSmallBn(n * side * side, [&](auto steps) {
      BnSingleDepthwise<decltype(steps)::value><<<c, 512, 0, st>>>(
          F(x), F(w), F(y), F(scale), F(bias), F(rm), F(rv), F(mean), F(inv),
          static_cast<int64_t *>(counter->DataPtr()), c, shift, stride,
          momentum, static_cast<float>(eps));
    });
    CUDA_CHECK(cudaGetLastError());
    return {y, mean, inv, bias};
  }
  LaunchBnMoments(x, rm, rv, counter, mean, inv, eps, momentum, n, c,
                  side * side, st);
  BnParams params{F(mean), F(inv), F(scale), F(bias)};
  auto launch = [&]<int Side, int S>() {
    // DepthwiseNormCount guarantees full blocks and complete warp groups.
    BnDepthwiseRow<Side, S>
        <<<y->NumElements() / (4 * kThreads), kThreads, 0, st>>>(
            reinterpret_cast<const float4 *>(F(x)), F(w),
            reinterpret_cast<float4 *>(F(y)), params, c);
  };
  if (side == 32 && stride == 1)
    launch.template operator()<32, 1>();
  else if (side == 32)
    launch.template operator()<32, 2>();
  else if (side == 16 && stride == 1)
    launch.template operator()<16, 1>();
  else if (side == 16)
    launch.template operator()<16, 2>();
  else if (stride == 1)
    launch.template operator()<8, 1>();
  else
    launch.template operator()<8, 2>();
  CUDA_CHECK(cudaGetLastError());
  return {y, mean, inv, bias};
}

Ts BnDepthwiseBackward(T x, T w, T scale, T affine, T mean, T inv, T dy,
                       int stride, Ts post) {
  AlignVisionRead(x);
  AlignVisionRead(w);
  AlignVisionRead(dy);
  const auto &s = x->Dims();
  auto st = Stream(x);
  auto dw = Make(w, w->Dims());
  if (x->is_nhwc()) {
    int n = s[0], c = s[1], side = s[2], width = side / stride;
    dy = NhwcConvGradient(x, dy, st);
    auto dpre = std::make_shared<Tensor>(s, x->Dtype(), x->GetDevice());
    dpre->set_nhwc(true);
    const int split = DivUp(n * width, 8);
    const int stats_count = post.empty() ? 0 : stride * split;
    Scratch pre(x, size_t(stats_count) * c * sizeof(float2));
    auto *stats = static_cast<float2 *>(pre.get());
    Scratch part(x, size_t(split) * c * 9 * sizeof(float));
    auto launch = [&](const auto *src) {
      using V = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
      auto run = [&]<int S>() {
        DepthwiseNhwcGradients<V, S, 16, 8, true>
            <<<dim3(DivUp(c, 32), split), dim3(16, 8), 0, st>>>(
                src, static_cast<const V *>(w->DataPtr()),
                static_cast<const V *>(dy->DataPtr()),
                static_cast<V *>(dpre->DataPtr()), part.fget(), n, c, side,
                side, width, width, F(affine));
      };
      T dscale, dbias;
      if (!post.empty()) {
        dscale = Make(x, {c});
        dbias = Make(x, {c});
        Scratch coeff(x, 3 * size_t(c) * sizeof(float));
        NhwcBnGradStats<V, true>(post[0], post[1], post[2], post[3], post[4],
                                 dy, dscale, dbias, coeff.fget(),
                                 n * width * width, c, true, st, {}, true);
        DispatchDepthwiseStrip(width, stride, [&]<int Side, int S>() {
          DepthwiseNhwcBnGrad<V, Side, S>
              <<<dim3(DivUp(c, 32), split), dim3(16, 8), 0, st>>>(
                  src, static_cast<const V *>(w->DataPtr()),
                  static_cast<const V *>(post[0]->DataPtr()),
                  static_cast<const uint8_t *>(post[4]->DataPtr()),
                  static_cast<const V *>(dy->DataPtr()),
                  static_cast<V *>(dpre->DataPtr()), part.fget(), c, F(affine),
                  coeff.fget(), F(mean), stats);
        });
      } else if (stride == 1)
        run.template operator()<1>();
      else
        run.template operator()<2>();
      CUDA_CHECK(cudaGetLastError());
      FilterReduction filter;
      if (int columns = FilterReduction::Columns(c * 9, split)) {
        filter = {part.fget(), F(dw), c * 9, split, DivUp(c * 9, columns)};
      } else {
        ReduceSplits(part.fget(), F(dw), c * 9, split, st);
      }
      auto grads = BatchNorm2dBackwardNhwcLow16<V, false, true>(
          x, scale, mean, inv, nullptr, dpre, true, false, {stats, stats_count},
          false, filter);
      if (dscale) return Ts{grads[0], dw, grads[1], grads[2], dscale, dbias};
      return Ts{grads[0], dw, grads[1], grads[2]};
    };
    if (x->Dtype() == DataType::kBFLOAT16)
      return launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()));
    return launch(static_cast<const __half *>(x->DataPtr()));
  }
  auto dpre = Make(x, s);
  dy = NchwFloat(dy);
  if (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) {
    auto aligned = Make(dy, dy->Dims());
    aligned->CopyFrom(dy);
    dy = aligned;
  }
  BnParams before{F(mean), F(inv), F(scale), F(affine)};
  int n = s[0], c = s[1], spatial = s[2] * s[3];
  if (!post.empty() && stride == 1 && UseChannelDepthwise(n, s[2])) {
    auto dscale = Make(x, {c}), dbias = Make(x, {c});
    PostGrad after = {reinterpret_cast<const float4 *>(F(post[0])),
                      static_cast<const uint8_t *>(post[4]->DataPtr()),
                      F(post[2]),
                      F(post[3]),
                      F(post[1]),
                      nullptr};
    auto dg = Make(x, {c}), db = Make(x, {c});
    DispatchChannelDepthwise(n, s[2], [&]<int Side, int Steps>() {
      DepthwiseChannelBackward<Side, Steps>
          <<<c, 512, 0, st>>>(F(x), F(w), F(dy), F(dpre), F(dw), c, before,
                              after, F(dg), F(db), F(dscale), F(dbias));
    });
    CUDA_CHECK(cudaGetLastError());
    return {dpre, dw, dg, db, dscale, dbias};
  }
  if (spatial < 1024 && n * spatial <= 16384) {
    LaunchDepthwiseGradients<true>(x, w, dy, dpre, dw, stride, st, before);
    auto grads = OrderedBnBackward<false>(x, dpre, mean, inv, scale, nullptr, n,
                                          c, spatial, st);
    return {grads[0], dw, grads[1], grads[2]};
  }
  // Keep each depthwise pass and its two ordered BN reductions on a
  // channel slice small enough to reuse activations in the L2 cache.
  // Only the channel range changes. The split and reduction order of
  // each channel are identical to the standalone kernels.
  int split = DepthwiseSplits(x);
  Scratch part(x, size_t(split) * c * 9 * sizeof(float));
  Scratch buf(x, size_t(c) * 17 * sizeof(float2));
  auto stats = static_cast<float2 *>(buf.get());
  auto coeff = stats + c * 16;
  auto dg = Make(x, {c}), db = Make(x, {c});
  T dscale, dbias;
  if (!post.empty()) {
    dscale = Make(x, {c});
    dbias = Make(x, {c});
  }
  int budget = (!post.empty() && n * spatial >= 131072 ? 18 : 24) << 20;
  int limit = std::max(24, budget / (n * spatial * 4));
  int group = DivUp(c, DivUp(c, limit));
  for (int first = 0; first < c; first += group) {
    int count = std::min(group, c - first);
    PostGrad after{};
    if (!post.empty()) {
      const auto &v = post[0], &gamma = post[1], &mu = post[2], &iv = post[3];
      const auto *mask = static_cast<const uint8_t *>(post[4]->DataPtr());
      OrderedBnGradStats<true>(v, dy, mu, iv, mask, dscale, dbias, stats, n, c,
                               spatial, st, first, count);
      after = {reinterpret_cast<const float4 *>(F(v)),
               mask,
               F(mu),
               F(iv),
               F(gamma),
               coeff};
    }
    DepthwiseChunk<true>(x, w, dy, dpre, stride, st, part.fget(), split, first,
                         count, before, after);
    OrderedBnGradStats<false>(x, dpre, mean, inv, nullptr, dg, db, stats, n, c,
                              spatial, st, first, count);
    ApplyBnGradPlanes<false, true><<<dim3(count, n), spatial / 4, 0, st>>>(
        reinterpret_cast<const float4 *>(F(x)),
        reinterpret_cast<float4 *>(F(dpre)), F(mean), F(inv), F(scale), coeff,
        c, first);
    CUDA_CHECK(cudaGetLastError());
  }
  ReduceSplits(part.fget(), F(dw), c * 9, split, st);
  if (dscale) return {dpre, dw, dg, db, dscale, dbias};
  return {dpre, dw, dg, db};
}

// A projection with stride two only contributes at even coordinates.
// The other three input pixels in every 2x2 cell retain their previous
// gradients. Pairwise addition rounds after the low-precision product.
template <class Pair>
__global__ void AddProjectionGrad(const Pair *__restrict__ src,
                                  Pair *__restrict__ dst, int count,
                                  int channels, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int pixel = i / channels, col = pixel % width;
  int offset = ((pixel - col) * 4 + col * 2) * channels + i % channels;
  dst[offset] = __hadd2(dst[offset], src[i]);
}

template <class Low>
void AddProjection(const void *src, const T &dst, int m, int c, int ow,
                   cudaStream_t st) {
  using Pair = typename Vec2Type<Low>::type;
  int count = m * (c / 2);
  AddProjectionGrad<<<DivUp(count, kThreads), kThreads, 0, st>>>(
      static_cast<const Pair *>(src), static_cast<Pair *>(dst->DataPtr()),
      count, c / 2, ow);
}

Ts Conv2dBackwardImpl(T x, T w, T dy, int s, int p, int g, bool nx, bool nw,
                      bool nb, const T &prior) {
  CHECK(x->Dtype() != DataType::kFLOAT32 ||
        (!x->is_nhwc() && !w->is_nhwc() && !dy->is_nhwc()));
  AlignVisionRead(x);
  AlignVisionRead(w);
  AlignVisionRead(dy);
  const auto &img = x->Dims();
  const auto &flt = w->Dims();
  const auto &out = dy->Dims();
  const int N = static_cast<int>(img[0]), Ci = static_cast<int>(img[1]),
            H = static_cast<int>(img[2]), W = static_cast<int>(img[3]);
  const int Co = static_cast<int>(flt[0]), kh = static_cast<int>(flt[2]),
            kw = static_cast<int>(flt[3]);
  const int Oh = static_cast<int>(out[2]), Ow = static_cast<int>(out[3]);
  const int S_out = Oh * Ow;
  cudaStream_t st = Stream(x);

  const bool projection = g == 1 && kh == 1 && kw == 1 && p == 0 && s == 2 &&
                          CanProject(x, w, dy, N, Ci, Co, H, W, Ow);
  const bool winograd =
      g == 1 && kh == 3 && kw == 3 && p == 1 && s == 1 && H == W && Ci == Co &&
      ((H == 32 && Ci % 32 == 0 && Ci <= 96) || (H == 16 && Ci == 128) ||
       (H == 8 && Ci == 256) || (H == 4 && Ci == 512)) &&
      N >= 32 && N <= 256 && N % 8 == 0 &&
      !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15);
  if (prior) {
    if (prior->GetDevice() != x->GetDevice() || prior->Dtype() != x->Dtype() ||
        prior->Dims() != x->Dims() || prior->is_nhwc() != x->is_nhwc() || !nx ||
        w->Dtype() != x->Dtype() || dy->Dtype() != x->Dtype() ||
        (reinterpret_cast<uintptr_t>(prior->DataPtr()) & 15))
      return {};
    if (x->Dtype() == DataType::kFLOAT32) {
      const bool pointwise = kh == 1 && kw == 1 && s == 1 && p == 0 &&
                             N >= 16 &&
                             CanUsePointwise(dy, w, prior, Co, Ci, H * W);
      if (x->is_nhwc() || w->is_nhwc() || dy->is_nhwc() ||
          !(projection || winograd || pointwise))
        return {};
    } else {
      if ((x->Dtype() != DataType::kFLOAT16 &&
           x->Dtype() != DataType::kBFLOAT16) ||
          (!(x->is_nhwc() && s == 2 && p == 0 && kh == 1 && kw == 1 &&
             Ci % 8 == 0 && H == 2 * Oh && W == 2 * Ow &&
             x->NumElements() <= INT32_MAX) &&
           !(x->is_nhwc() && dy->is_nhwc() && s == 1 && kh == 1 && kw == 1 &&
             g == 1 && p == 0 && Ci >= 24 && Ci % 8 == 0 &&
             Co == int64_t(Ci) * 6 && int64_t(N) * S_out >= 2048 &&
             SupportsMma(x)) &&
           !(UseMmaConv(x, w, s, p, g) && dy->is_nhwc() &&
             !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15))))
        return {};
    }
  }

  // NHWC mixed-precision backward.
  if (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) {
    const bool is_bf16 = (x->Dtype() == DataType::kBFLOAT16);
    const int dt_code = is_bf16 ? 0 : 1;
    const cudaDataType_t c_dt = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;

    auto compute_nhwc_db = [&](const T &dy_nhwc) -> T {
      if (!nb) return nullptr;
      auto db = Make(x, {Co});
      if (is_bf16) {
        BiasGradNhwcLow16Kernel<__nv_bfloat16>
            <<<DivUp(Co, kThreads), kThreads, 0, st>>>(
                static_cast<const __nv_bfloat16 *>(dy_nhwc->DataPtr()), F(db),
                N * S_out, Co);
      } else {
        BiasGradNhwcLow16Kernel<__half>
            <<<DivUp(Co, kThreads), kThreads, 0, st>>>(
                static_cast<const __half *>(dy_nhwc->DataPtr()), F(db),
                N * S_out, Co);
      }
      CUDA_CHECK(cudaGetLastError());
      return db;
    };

    // (1) NHWC Depthwise 3x3 Backward (MobileNetV2)
    if (x->is_nhwc() && g == Ci && g == Co && kh == 3 && kw == 3 && p == 1 &&
        (s == 1 || s == 2) && (Ci % 2 == 0)) {
      T dy_nhwc = NhwcConvGradient(x, dy, st);
      T dx, dw;
      constexpr int kCols = 16, kRows = 8;
      const bool combined =
          nx && nw && H % s == 0 && W % s == 0 &&
          x->NumElements() <= INT32_MAX && int64_t(N) * Ow <= 65535 * kRows &&
          int64_t(DivUp(int64_t(N) * Ow, kRows)) * Ci * 9 <= INT32_MAX;
      if (nx) {
        dx = std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
        dx->set_nhwc(true);
        if (!combined)
          LaunchNhwcColumns<true>(dy_nhwc, w, nullptr, dx, N, Ci, H, W, Oh, Ow,
                                  s, st);
      }
      if (nw) {
        dw = Make(w, flt);
        const int gx = DivUp(Ci, 2 * kCols);
        const int split_m =
            combined
                ? DivUp(N * Ow, kRows)
                : std::max(
                      1, std::min(N * Oh, std::max(1, 768 / std::max(1, gx))));
        Scratch part(x, size_t(split_m) * Ci * 9 * sizeof(float));
        dim3 grid(gx, split_m);
        dim3 block(kCols, kRows);
        auto launch = [&](const auto *input, auto stride) {
          using V = std::remove_const_t<std::remove_pointer_t<decltype(input)>>;
          constexpr int S = decltype(stride)::value;
          auto *grad = static_cast<const V *>(dy_nhwc->DataPtr());
          if (combined) {
            DepthwiseNhwcGradients<V, S, kCols, kRows><<<grid, block, 0, st>>>(
                input, static_cast<const V *>(w->DataPtr()), grad,
                static_cast<V *>(dx->DataPtr()), part.fget(), N, Ci, H, W, Oh,
                Ow);
          } else {
            DepthwiseDw3x3NhwcPairs<V, S, kCols, kRows><<<grid, block, 0, st>>>(
                input, grad, part.fget(), N, Ci, H, W, Oh, Ow, split_m);
          }
        };
        auto dispatch = [&](auto stride) {
          if (is_bf16)
            launch(static_cast<const __nv_bfloat16 *>(x->DataPtr()), stride);
          else
            launch(static_cast<const __half *>(x->DataPtr()), stride);
        };
        if (s == 1)
          dispatch(std::integral_constant<int, 1>{});
        else
          dispatch(std::integral_constant<int, 2>{});
        CUDA_CHECK(cudaGetLastError());
        ReduceSplits(part.fget(), F(dw), Ci * 9, split_m, st);
      }
      return {dx, dw, compute_nhwc_db(dy_nhwc)};
    }

    // Pointwise convolution is a matrix product over flattened NHWC.

    if (x->is_nhwc() && g == 1 && kh == 1 && kw == 1 && p == 0 &&
        (s == 1 || (s == 2 && (Ci % 8 == 0)))) {
      T dy_nhwc = NhwcConvGradient(x, dy, st);
      T dx, dw;
      const int M = N * S_out;
      auto weight_gradient = [&](cudaStream_t st) {
        if (nw) {
          dw = Make(w, flt);
          const void *x_ptr = x->DataPtr();
          Scratch x_sub(x, (s == 2) ? size_t(M) * Ci * 2 : 0);
          if (s == 2) {
            const int C8 = Ci >> 3;
            if (is_bf16) {
              SubsampleNhwcS2Vec8Kernel<__nv_bfloat16>
                  <<<DivUp(int64_t(M) * C8, kThreads), kThreads, 0, st>>>(
                      static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                      static_cast<__nv_bfloat16 *>(x_sub.get()), N, C8, H, W,
                      Oh, Ow);
            } else {
              SubsampleNhwcS2Vec8Kernel<__half>
                  <<<DivUp(int64_t(M) * C8, kThreads), kThreads, 0, st>>>(
                      static_cast<const __half *>(x->DataPtr()),
                      static_cast<__half *>(x_sub.get()), N, C8, H, W, Oh, Ow);
            }
            CUDA_CHECK(cudaGetLastError());
            x_ptr = x_sub.get();
          }
          // The weight gradient is already in the expected FP32 layout.
          if (!TryMmaPointGrad(x_ptr, dy_nhwc, dw, M, Ci, Co, st))
            MultiplyAmp(x, st, CUBLAS_OP_N, CUBLAS_OP_T, Ci, Co, M, x_ptr,
                        dy_nhwc->DataPtr(), F(dw), c_dt, CUDA_R_32F);
        }
      };
      auto input_gradient = [&](cudaStream_t st) {
        if (nx) {
          // For a stride-one expansion Lt can add the pending residual in
          // FP32 before converting dX once. Keep C and D distinct during
          // tuning.
          dx = (s == 2 && prior)
                   ? prior
                   : std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
          dx->set_nhwc(true);
          if (s == 1) {
            if (prior || !TryMmaPointwise<true>(dy_nhwc, w, dx, M, Co, Ci, st))
              MultiplyAmp(x, st, CUBLAS_OP_N, CUBLAS_OP_N, Ci, M, Co,
                          w->DataPtr(), dy_nhwc->DataPtr(), dx->DataPtr(), c_dt,
                          c_dt, 1, prior ? prior->DataPtr() : nullptr);
          } else {
            Scratch sdx(x, size_t(M) * Ci * 2);
            MultiplyAmp(x, st, CUBLAS_OP_N, CUBLAS_OP_N, Ci, M, Co,
                        w->DataPtr(), dy_nhwc->DataPtr(), sdx.get(), c_dt,
                        c_dt);
            const int C8 = Ci >> 3;
            if (prior) {
              if (is_bf16)
                AddProjection<__nv_bfloat16>(sdx.get(), dx, M, Ci, Ow, st);
              else
                AddProjection<__half>(sdx.get(), dx, M, Ci, Ow, st);
            } else if (is_bf16) {
              ScatterNhwcS2Vec8Kernel<__nv_bfloat16>
                  <<<DivUp(int64_t(N) * H * W * C8, kThreads), kThreads, 0,
                     st>>>(static_cast<const __nv_bfloat16 *>(sdx.get()),
                           static_cast<__nv_bfloat16 *>(dx->DataPtr()), N, C8,
                           H, W, Oh, Ow);
            } else {
              ScatterNhwcS2Vec8Kernel<__half>
                  <<<DivUp(int64_t(N) * H * W * C8, kThreads), kThreads, 0,
                     st>>>(static_cast<const __half *>(sdx.get()),
                           static_cast<__half *>(dx->DataPtr()), N, C8, H, W,
                           Oh, Ow);
            }
            CUDA_CHECK(cudaGetLastError());
          }
        }
      };
      // Tiny expansion products compete for the same execution resources.
      bool parallel = nx && nw && s == 1 && (Ci > Co || M > 2048 || Ci > 192);
      ConvGradients(x, st, parallel, weight_gradient, input_gradient);
      return {dx, dw, compute_nhwc_db(dy_nhwc)};
    }

    if (!nx && nw && UseRgbColumns(x, w, s, p, g)) {
      T dy_nhwc = NhwcConvGradient(x, dy, st);
      auto dw = Make(w, flt);
      RgbProduct<true>(x, dw, dy_nhwc, N, Co, st);
      return {nullptr, dw, compute_nhwc_db(dy_nhwc)};
    }

    // Backpropagate through the padded stem and discard padded lanes.
    if (!x->is_nhwc() && g == 1 && Ci == 3 && Co >= 8 && (Co % 8 == 0) &&
        N >= 16) {
      T dy_nhwc = NhwcConvGradient(x, dy, st);
      const Shape xp_d = {N, 8, H, W};
      const Shape wp_d = {Co, 8, kh, kw};
      auto h = GetHandle(x);
      T dx, dw;
      bool ok = true;
      if (nx) {
        Scratch sw(x, size_t(Co) * kh * kw * 8 * 2);
        Scratch sdx(x, size_t(N) * H * W * 8 * 2);
        if (is_bf16) {
          PadFilterC3ToC8NhwcKernel<__nv_bfloat16>
              <<<DivUp(int64_t(Co) * kh * kw, kThreads), kThreads, 0, st>>>(
                  static_cast<const __nv_bfloat16 *>(w->DataPtr()),
                  static_cast<__nv_bfloat16 *>(sw.get()), Co, kh * kw);
        } else {
          PadFilterC3ToC8NhwcKernel<__half>
              <<<DivUp(int64_t(Co) * kh * kw, kThreads), kThreads, 0, st>>>(
                  static_cast<const __half *>(w->DataPtr()),
                  static_cast<__half *>(sw.get()), Co, kh * kw);
        }
        CUDA_CHECK(cudaGetLastError());
        auto &pdx =
            GetOrBuildV9AmpPlan(h, 1, dt_code, xp_d, wp_d, out, s, p, sdx.get(),
                                sw.get(), dy_nhwc->DataPtr(), st, x);
        if (pdx.valid) {
          ExecuteV9AmpPlan(h, pdx, x, sdx.get(), sw.get(), dy_nhwc->DataPtr());
          dx = std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
          if (is_bf16) {
            UnpadC8NhwcToC3NchwKernel<__nv_bfloat16>
                <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                    static_cast<const __nv_bfloat16 *>(sdx.get()),
                    static_cast<__nv_bfloat16 *>(dx->DataPtr()), N, H * W);
          } else {
            UnpadC8NhwcToC3NchwKernel<__half>
                <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                    static_cast<const __half *>(sdx.get()),
                    static_cast<__half *>(dx->DataPtr()), N, H * W);
          }
          CUDA_CHECK(cudaGetLastError());
        } else {
          ok = false;
        }
      }
      if (ok && nw) {
        Scratch sx(x, size_t(N) * H * W * 8 * 2);
        Scratch sdw(x, size_t(Co) * kh * kw * 8 * 4);
        if (is_bf16) {
          PadC3NchwToC8NhwcKernel<__nv_bfloat16>
              <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                  static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                  static_cast<__nv_bfloat16 *>(sx.get()), N, H * W);
        } else {
          PadC3NchwToC8NhwcKernel<__half>
              <<<DivUp(int64_t(N) * H * W, kThreads), kThreads, 0, st>>>(
                  static_cast<const __half *>(x->DataPtr()),
                  static_cast<__half *>(sx.get()), N, H * W);
        }
        CUDA_CHECK(cudaGetLastError());
        auto &pdw =
            GetOrBuildV9AmpPlan(h, 2, dt_code, xp_d, wp_d, out, s, p, sx.get(),
                                sdw.get(), dy_nhwc->DataPtr(), st, x);
        if (pdw.valid) {
          ExecuteV9AmpPlan(h, pdw, x, sx.get(), sdw.get(), dy_nhwc->DataPtr());
          dw = Make(w, flt);
          const int64_t tot = int64_t(Co) * 3 * kh * kw;
          if (pdw.dw_fp32) {
            UnpadFilterC8NhwcToC3NchwKernel<float>
                <<<DivUp(tot, kThreads), kThreads, 0, st>>>(
                    static_cast<const float *>(sdw.get()), F(dw), Co, kh * kw);
          } else if (is_bf16) {
            UnpadFilterC8NhwcToC3NchwKernel<__nv_bfloat16>
                <<<DivUp(tot, kThreads), kThreads, 0, st>>>(
                    static_cast<const __nv_bfloat16 *>(sdw.get()), F(dw), Co,
                    kh * kw);
          } else {
            UnpadFilterC8NhwcToC3NchwKernel<__half>
                <<<DivUp(tot, kThreads), kThreads, 0, st>>>(
                    static_cast<const __half *>(sdw.get()), F(dw), Co, kh * kw);
          }
          CUDA_CHECK(cudaGetLastError());
        } else {
          ok = false;
        }
      }
      if (ok) {
        return {dx, dw, compute_nhwc_db(dy_nhwc)};
      }
    }

    // (4) Dense 3x3 / general NHWC cuDNN v9 Tensor Core Backward
    if (g == 1 && Ci >= 8 && Co >= 8 && (Ci % 8 == 0) && (Co % 8 == 0) &&
        N >= 16) {
      T dy_nhwc = NhwcConvGradient(x, dy, st);
      auto h = GetHandle(x);
      T dx, dw;
      if (UseMmaConv(x, w, s, p, g) &&
          !(reinterpret_cast<uintptr_t>(dy_nhwc->DataPtr()) & 15)) {
        ConvGradients(
            x, st, nx && nw,
            [&](cudaStream_t st) {
              if (nw) {
                dw = Make(w, flt);
                LaunchMmaFilterGrad(x, dy_nhwc, dw, N, st);
              }
            },
            [&](cudaStream_t st) {
              if (nx) {
                dx = prior ? prior
                           : std::make_shared<Tensor>(img, x->Dtype(),
                                                      x->GetDevice());
                dx->set_nhwc(true);
                if (prior)
                  LaunchMmaConv<true, true>(dy_nhwc, w, dx, N, st);
                else
                  LaunchMmaConv<true>(dy_nhwc, w, dx, N, st);
              }
            });
        return {dx, dw, compute_nhwc_db(dy_nhwc)};
      }
      const bool need_w_trans = nx && !w->is_nhwc() && (kh * kw > 1);
      Scratch sw(x, need_w_trans ? w->NumElements() * 2 : 0);
      void *w_ptr = w->DataPtr();
      if (need_w_trans) {
        if (is_bf16) {
          LaunchFilterToNhwc(static_cast<const __nv_bfloat16 *>(w->DataPtr()),
                             static_cast<__nv_bfloat16 *>(sw.get()), Co, Ci, kh,
                             kw, st);
        } else {
          LaunchFilterToNhwc(static_cast<const __half *>(w->DataPtr()),
                             static_cast<__half *>(sw.get()), Co, Ci, kh, kw,
                             st);
        }
        w_ptr = sw.get();
      }
      Scratch sx(x, (nw && !x->is_nhwc()) ? x->NumElements() * 2 : 0);
      void *x_ptr = x->DataPtr();
      if (nw && !x->is_nhwc()) {
        if (is_bf16) {
          NchwToNhwcCastKernel<__nv_bfloat16, __nv_bfloat16>
              <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<const __nv_bfloat16 *>(x->DataPtr()),
                  static_cast<__nv_bfloat16 *>(sx.get()), N, Ci, H * W);
        } else {
          NchwToNhwcCastKernel<__half, __half>
              <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                  static_cast<const __half *>(x->DataPtr()),
                  static_cast<__half *>(sx.get()), N, Ci, H * W);
        }
        CUDA_CHECK(cudaGetLastError());
        x_ptr = sx.get();
      }
      if (nx) {
        dx = std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
        dx->set_nhwc(true);
      }
      // Large reductions over 16x16 tiles favor cuDNN's direct filter gradient.
      const bool f4_dw =
          nw && UseF4(x, w, s, p, g) && UseF4WeightGrad(x, H, Ci);
      Scratch sdw(x, nw && !f4_dw ? w->NumElements() * 4 : 0);
      if (nw) dw = Make(w, flt);

      V9AmpPlanEntry *pdx = nullptr;
      V9AmpPlanEntry *pdw = nullptr;
      bool ok = true;
      const bool use_f4 = nx && UseF4(x, w, s, p, g);
      if (nx && !use_f4) {
        pdx = &GetOrBuildV9AmpPlan(h, 1, dt_code, img, flt, out, s, p,
                                   dx->DataPtr(), w_ptr, dy_nhwc->DataPtr(), st,
                                   x);
        if (!pdx->valid) ok = false;
      }
      if (ok && nw && !f4_dw) {
        pdw = &GetOrBuildV9AmpPlan(h, 2, dt_code, img, flt, out, s, p, x_ptr,
                                   sdw.get(), dy_nhwc->DataPtr(), st, x);
        if (!pdw->valid) ok = false;
      }
      if (ok) {
        if (use_f4) {
          ConvolveF4<true>(dy_nhwc, w, dx, N, Ci, H, st);
        } else if (nx) {
          ExecuteV9AmpPlan(h, *pdx, x, dx->DataPtr(), w_ptr,
                           dy_nhwc->DataPtr());
          if (!x->is_nhwc()) {
            auto dx_nchw =
                std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
            if (is_bf16) {
              NhwcToNchwCastKernel<__nv_bfloat16, __nv_bfloat16>
                  <<<DivUp(dx->NumElements(), kThreads), kThreads, 0, st>>>(
                      static_cast<const __nv_bfloat16 *>(dx->DataPtr()),
                      static_cast<__nv_bfloat16 *>(dx_nchw->DataPtr()), N, Ci,
                      H * W);
            } else {
              NhwcToNchwCastKernel<__half, __half>
                  <<<DivUp(dx->NumElements(), kThreads), kThreads, 0, st>>>(
                      static_cast<const __half *>(dx->DataPtr()),
                      static_cast<__half *>(dx_nchw->DataPtr()), N, Ci, H * W);
            }
            CUDA_CHECK(cudaGetLastError());
            dx = dx_nchw;
          }
        }
        if (f4_dw) {
          WgradAmpF4(TransformF4Input(x, N, Ci, H, st), dy_nhwc, dw, N, Ci, H,
                     st);
        } else if (nw) {
          ExecuteV9AmpPlan(h, *pdw, x, x_ptr, sdw.get(), dy_nhwc->DataPtr());
          if (pdw->dw_fp32) {
            LaunchFilterToNchwFp32(static_cast<const float *>(sdw.get()), F(dw),
                                   Co, Ci, kh, kw, st);
          } else if (is_bf16) {
            LaunchFilterToNchwFp32(
                static_cast<const __nv_bfloat16 *>(sdw.get()), F(dw), Co, Ci,
                kh, kw, st);
          } else {
            LaunchFilterToNchwFp32(static_cast<const __half *>(sdw.get()),
                                   F(dw), Co, Ci, kh, kw, st);
          }
        }
        return {dx, dw, compute_nhwc_db(dy_nhwc)};
      }
    }

    auto x32 = NchwFloat(x);
    auto w32 = NchwFloat(w);
    auto grads = Conv2dBackwardImpl(x32, w32, NchwFloat(dy), s, p, g, nx, nw,
                                    nb, nullptr);
    if (nx && x->is_nhwc()) {
      auto dx = std::make_shared<Tensor>(img, x->Dtype(), x->GetDevice());
      dx->set_nhwc(true);
      if (is_bf16)
        NchwToNhwcCastKernel<__nv_bfloat16, float>
            <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                F(grads[0]), static_cast<__nv_bfloat16 *>(dx->DataPtr()), N, Ci,
                H * W);
      else
        NchwToNhwcCastKernel<__half, float>
            <<<DivUp(x->NumElements(), kThreads), kThreads, 0, st>>>(
                F(grads[0]), static_cast<__half *>(dx->DataPtr()), N, Ci,
                H * W);
      CUDA_CHECK(cudaGetLastError());
      grads[0] = dx;
    }
    return grads;
  }

  T dx, dw, db;
  auto compute_bias_grad = [&]() {
    if (!nb) return;
    auto h = GetHandle(x);
    auto &a = Plan(h, x, w, s, p, g);
    db = Make(x, {Co});
    DNN(cudnnConvolutionBackwardBias(h, &kOne, a.output, F(dy), &kZero,
                                     a.channel, F(db)));
  };

  // NCHW pointwise convolution, including stride-two projections.
  const bool is_1x1 =
      (g == 1 && kh == 1 && kw == 1 && p == 0 && (s == 1 || s == 2));
  if (projection) {
    if (nx) {
      dx = prior ? prior : Make(x, img);
      if (prior)
        ProjectPointwise<false, true>(dy, w, dx, N, Co, Ci, S_out, st);
      else
        ProjectPointwise<false>(dy, w, dx, N, Co, Ci, S_out, st);
    }
    if (nw) {
      dw = Make(w, flt);
      LaunchPointGrad<64, 64, 16, 4, 4, true>(x, dy, dw, N, Ci, Co, S_out, st);
    }
    compute_bias_grad();
    return {dx, dw, db};
  }
  const bool use_1x1_dx = is_1x1 && nx && s == 2;
  const bool use_1x1_dw = is_1x1 && nw;
  if (use_1x1_dx || use_1x1_dw) {
    auto bh = GetBlas(x);
    if (s == 1) {
      if (N >= 16 && S_out % 16 == 0 && (S_out & (S_out - 1)) == 0 && Ci > 0 &&
          Co > 0 && Co <= 32 * 65535 && x->NumElements() <= INT32_MAX &&
          dy->NumElements() <= INT32_MAX && w->NumElements() <= INT32_MAX &&
          !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) &&
          !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15)) {
        dw = Make(w, flt);
        // Avoid computing padded channels on the widest feature maps.
        if (S_out >= 32 && Ci == 24 && Co % 48 == 0)
          LaunchPointGrad<24, 48, 32, 3, 4>(x, dy, dw, N, Ci, Co, S_out, st);
        else if (S_out >= 32 && Co == 24 && Ci % 48 == 0)
          LaunchPointGrad<48, 24, 32, 4, 3>(x, dy, dw, N, Ci, Co, S_out, st);
        else if (S_out >= 32 && Ci == 16 && Co % 96 == 0)
          LaunchPointGrad<16, 96, 32, 2, 6>(x, dy, dw, N, Ci, Co, S_out, st);
        // Use fewer, denser tiles for the 96- and 160-channel projections
        // once there are enough spatial positions to keep the GPU busy.
        else if (std::max(Ci, Co) % 96 == 0 &&
                 ((std::min(Ci, Co) == 96 && N * S_out >= 4096) ||
                  (std::min(Ci, Co) == 160 && N * S_out >= 2048)))
          LaunchPointGrad<96, 96, 16, 6, 6>(x, dy, dw, N, Ci, Co, S_out, st);
        else if (Ci <= 32 && Co <= 32)
          LaunchPointGrad<32, 32>(x, dy, dw, N, Ci, Co, S_out, st);
        else if (Ci <= 32)
          LaunchPointGrad<32, 64>(x, dy, dw, N, Ci, Co, S_out, st);
        else if (Co <= 32)
          LaunchPointGrad<64, 32>(x, dy, dw, N, Ci, Co, S_out, st);
        else
          LaunchPointGrad<64, 64>(x, dy, dw, N, Ci, Co, S_out, st);
      } else if (N == 1) {
        dw = Make(w, flt);
        SgemmFp32(bh, CUBLAS_OP_T, CUBLAS_OP_N, Ci, Co, S_out, F(x), S_out,
                  F(dy), S_out, 0.f, F(dw), Ci);
      } else if (S_out >= 16) {
        dw = Make(w, flt);
        const int64_t w_numel = int64_t(Co) * Ci;
        if (int64_t(N) * w_numel <= 8LL * 1024 * 1024) {
          Scratch part(x, size_t(N) * w_numel * sizeof(float));
          SgemmBatchedFp32(bh, CUBLAS_OP_T, CUBLAS_OP_N, Ci, Co, S_out, F(x),
                           S_out, int64_t(Ci) * S_out, F(dy), S_out,
                           int64_t(Co) * S_out, 0.f, part.fget(), Ci, w_numel,
                           N);
          ReduceSplits(part.fget(), F(dw), static_cast<int>(w_numel), N, st);
        } else {
          const int M = N * S_out;
          Scratch sx(x, size_t(M) * Ci * sizeof(float));
          Scratch sdy(x, size_t(M) * Co * sizeof(float));
          LaunchNchwToNhwc(F(x), sx.fget(), N, Ci, S_out, st);
          LaunchNchwToNhwc(F(dy), sdy.fget(), N, Co, S_out, st);
          SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_T, Ci, Co, M, sx.fget(), Ci,
                    sdy.fget(), Co, 0.f, F(dw), Ci);
        }
      } else {
        const int M = N * S_out;
        dw = Make(w, flt);
        Scratch sx(x, size_t(M) * Ci * sizeof(float));
        Scratch sdy(x, size_t(M) * Co * sizeof(float));
        LaunchNchwToNhwc(F(x), sx.fget(), N, Ci, S_out, st);
        LaunchNchwToNhwc(F(dy), sdy.fget(), N, Co, S_out, st);
        SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_T, Ci, Co, M, sx.fget(), Ci,
                  sdy.fget(), Co, 0.f, F(dw), Ci);
      }
    } else {
      const int M = N * S_out;
      Scratch sdy(x, size_t(M) * Co * sizeof(float));
      LaunchNchwToNhwc(F(dy), sdy.fget(), N, Co, S_out, st);
      if (use_1x1_dx) {
        dx = Make(x, img);
        Scratch sdx(x, size_t(M) * Ci * sizeof(float));
        SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_N, Ci, M, Co, F(w), Ci, sdy.fget(),
                  Co, 0.f, sdx.fget(), Ci);
        ScatterNhwcToNchwS2Kernel<<<DivUp(x->NumElements(), kThreads), kThreads,
                                    0, st>>>(sdx.fget(), F(dx), N, Ci, H, W, Oh,
                                             Ow);
        CUDA_CHECK(cudaGetLastError());
      }
      if (use_1x1_dw) {
        dw = Make(w, flt);
        Scratch sx(x, size_t(M) * Ci * sizeof(float));
        SubsampleNchwToNhwcS2Kernel<<<DivUp(int64_t(M) * Ci, kThreads),
                                      kThreads, 0, st>>>(F(x), sx.fget(), N, Ci,
                                                         H, W, Oh, Ow);
        CUDA_CHECK(cudaGetLastError());
        SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_T, Ci, Co, M, sx.fget(), Ci,
                  sdy.fget(), Co, 0.f, F(dw), Ci);
      }
    }
  }
  // Leave the dense input gradient warm for the preceding normalization.
  // Both gradients consume dy, but only dW streams the entire input.
  if (is_1x1 && s == 1 && nx && N >= 16) {
    if (prior) {
      if (!TryPointwise<false, true>(dy, w, prior, Co, Ci, H * W, st))
        return {};
      dx = prior;
    } else {
      auto trial = Make(x, img);
      if (TryPointwise<false>(dy, w, trial, Co, Ci, H * W, st)) dx = trial;
    }
  }

  // NCHW depthwise convolution and gradients.
  const bool is_dw3x3 = (g == Ci && g == Co && kh == 3 && kw == 3 && p == 1 &&
                         (s == 1 || s == 2));
  if (is_dw3x3 && nx && nw && H % s == 0 && W % 4 == 0 && N >= 2 &&
      x->NumElements() <= INT32_MAX &&
      !((reinterpret_cast<uintptr_t>(x->DataPtr()) |
         reinterpret_cast<uintptr_t>(dy->DataPtr())) &
        15)) {
    dx = Make(x, img);
    dw = Make(w, flt);
    LaunchDepthwiseGradients<false>(x, w, dy, dx, dw, s, st);
  }
  if (is_dw3x3 && nx && !dx) {
    dx = Make(x, img);
    const int blocks = DivUp(x->NumElements(), kThreads);
    if (s == 1 && W % 4 == 0 && x->NumElements() <= INT32_MAX &&
        !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15)) {
      int tiles = x->NumElements() / 4;
      DepthwiseRow4<true><<<DivUp(tiles, kThreads), kThreads, 0, st>>>(
          F(dy), F(w), nullptr, F(dx), Ci, H, W, tiles);
    } else if (s == 2 && H == 2 * Oh && W == 2 * Ow &&
               x->NumElements() <= INT32_MAX) {
      DepthwiseDxStride2<<<DivUp(dy->NumElements(), kThreads), kThreads, 0,
                           st>>>(F(dy), F(w), F(dx), Ci, Oh, Ow,
                                 dy->NumElements());
    } else if (s == 1) {
      DepthwiseDx3x3Kernel<1><<<blocks, kThreads, 0, st>>>(F(dy), F(w), F(dx),
                                                           N, Ci, H, W, Oh, Ow);
    } else {
      DepthwiseDx3x3Kernel<2><<<blocks, kThreads, 0, st>>>(F(dy), F(w), F(dx),
                                                           N, Ci, H, W, Oh, Ow);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  if (is_dw3x3 && nw && !dw && N >= 2) {
    dw = Make(w, flt);
    int split = 1;
    if (H >= 16) {
      split = std::min(N, 8);
    } else if (H >= 8) {
      split = std::min(N, 4);
    } else {
      split = std::min(N, 2);
    }
    bool row4 = H % s == 0 && W % (4 * s) == 0 &&
                x->NumElements() <= INT32_MAX &&
                !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) &&
                !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15);
    if (row4) split = std::min({N, 32, DivUp(int64_t(N) * Oh * Ow, 4096)});
    Scratch part(x, size_t(split) * Ci * 9 * sizeof(float));
    if (row4) {
      if (s == 2)
        DepthwiseDwRow4<2><<<dim3(Ci, split), kThreads, 0, st>>>(
            F(x), F(dy), part.fget(), N, Ci, H, W, split);
      else
        DepthwiseDwRow4<1><<<dim3(Ci, split), kThreads, 0, st>>>(
            F(x), F(dy), part.fget(), N, Ci, H, W, split);
    } else if (s == 1) {
      DepthwiseDw3x3PartialKernel<1><<<dim3(Ci, split), kThreads, 0, st>>>(
          F(x), F(dy), part.fget(), N, Ci, H, W, Oh, Ow, split);
    } else {
      DepthwiseDw3x3PartialKernel<2><<<dim3(Ci, split), kThreads, 0, st>>>(
          F(x), F(dy), part.fget(), N, Ci, H, W, Oh, Ow, split);
    }
    CUDA_CHECK(cudaGetLastError());
    ReduceSplits(part.fget(), F(dw), Ci * 9, split, st);
  }

  if (nw && !dw && g == 1 && kh == 3 && kw == 3 && p == 1 && s == 1 &&
      Ci == 3 && Co % 2 == 0 && H == 32 && W == 32 && N >= 16 && N <= 65535 &&
      x->NumElements() <= INT32_MAX && dy->NumElements() <= INT32_MAX) {
    dw = Make(w, flt);
    Scratch part(x, size_t(N) * Co * 27 * sizeof(float));
    StemRows<<<dim3(DivUp(Co, 8), N), 128, 0, st>>>(F(x), F(dy), part.fget(),
                                                    Co);
    CUDA_CHECK(cudaGetLastError());
    ReduceSplits(part.fget(), F(dw), Co * 27, N, st);
  }

  if (winograd) {
    bool input = nx && !dx;
    bool weight =
        nw && !dw && !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15);
    if (input || weight) {
      if (input) dx = Make(x, img);
      if (weight) dw = Make(w, flt);
      auto run = [&]<int Side>() {
        WinogradBackward<Side>(x, dy, w, input ? dx : nullptr,
                               weight ? dw : nullptr, N, Ci, st, prior);
      };
      if (H == 32)
        run.template operator()<32>();
      else if (H == 16)
        run.template operator()<16>();
      else if (H == 8)
        run.template operator()<8>();
      else
        run.template operator()<4>();
    }
  }
  // Stride-two dense convolution via bounded patch buffers and SGEMM.

  const bool dense_3x3_s2 = (g == 1 && kh == 3 && kw == 3 && p == 1 && s == 2 &&
                             N >= 16 && Ci >= 16 && Co >= 16);
  if (dense_3x3_s2 && Ci == 64 && Co == 128 && H == 32 && W == 32 && N <= 256 &&
      !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) &&
      !(reinterpret_cast<uintptr_t>(w->DataPtr()) & 15) &&
      !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15)) {
    if (nx && !dx) {
      dx = Make(x, img);
      DownsampleInputGrad<<<dim3(N * 2, 4), 128, 0, st>>>(F(dy), F(w), F(dx));
      CUDA_CHECK(cudaGetLastError());
    }
    if (nw && !dw) {
      dw = Make(w, flt);
      constexpr int splits = 16;
      Scratch partial(x, size_t(splits) * w->NumElements() * sizeof(float));
      DownsampleFilterGrad<<<dim3(8, 2, splits), 128, 0, st>>>(
          F(x), F(dy), partial.fget(), N * 8);
      CUDA_CHECK(cudaGetLastError());
      ReduceSplits(partial.fget(), F(dw), w->NumElements(), splits, st);
    }
  }
  const bool use_mk_dx = dense_3x3_s2 && nx && !dx;
  const bool use_mk_dw = dense_3x3_s2 && nw && !dw;
  if (use_mk_dx || use_mk_dw) {
    auto bh = GetBlas(x);
    const int K = Ci * 9;
    const int chunk = ChooseIm2ColChunk(N, Oh, Ow, Ci);
    Scratch scol(x, size_t(chunk) * S_out * K * sizeof(float));
    Scratch sdy(x, size_t(chunk) * S_out * Co * sizeof(float));
    const bool planes = H == 2 * Oh && W == 2 * Ow && S_out % 8 == 0 &&
                        Ci % 32 == 0 && chunk <= 65535 &&
                        int64_t(chunk) * Co * S_out <= INT32_MAX &&
                        int64_t(chunk) * K * S_out <= INT32_MAX &&
                        !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 7) &&
                        !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15);
    Scratch sx(x, !planes && use_mk_dw
                      ? size_t(chunk) * H * W * Ci * sizeof(float)
                      : 0);
    if (use_mk_dx) dx = Make(x, img);
    if (use_mk_dw) dw = Make(w, flt);
    for (int n0 = 0; n0 < N; n0 += chunk) {
      const int cn = std::min(chunk, N - n0);
      const int Mcol = cn * S_out;
      if (planes) {
        const int work = Mcol * Ci;
        LaunchNchwToNhwc(F(dy) + size_t(n0) * Co * S_out, sdy.fget(), cn, Co,
                         S_out, st);
        if (use_mk_dx) {
          SgemmFp32(bh, CUBLAS_OP_T, CUBLAS_OP_T, Mcol, K, Co, sdy.fget(), Co,
                    F(w), K, 0.f, scol.fget(), Mcol);
          ScatterStride2<<<DivUp(work, kThreads), kThreads, 0, st>>>(
              scol.fget(), F(dx) + size_t(n0) * Ci * H * W, cn, Ci, Oh, Ow);
          CUDA_CHECK(cudaGetLastError());
        }
        if (use_mk_dw) {
          GatherStride2<<<dim3(S_out / 8, Ci / 32, cn), 256, 0, st>>>(
              F(x) + size_t(n0) * Ci * H * W, scol.fget(), Ci, Oh, Ow);
          CUDA_CHECK(cudaGetLastError());
          SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_T, K, Co, Mcol, scol.fget(), K,
                    sdy.fget(), Co, n0 ? 1.f : 0.f, F(dw), K);
        }
        continue;
      }
      LaunchNchwToNhwc(F(dy) + size_t(n0) * Co * S_out, sdy.fget(), cn, Co,
                       S_out, st);
      if (use_mk_dx) {
        SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_N, K, Mcol, Co, F(w), K,
                  sdy.fget(), Co, 0.f, scol.fget(), K);
        const int hw = H * W;
        const int thr = std::min(kThreads, std::max(32, hw));
        dim3 grid(DivUp(hw, thr), Ci, cn);
        float *dx_chunk = F(dx) + size_t(n0) * Ci * hw;
        Col2Im3x3MKKernel<2>
            <<<grid, thr, 0, st>>>(scol.fget(), dx_chunk, Ci, H, W, Oh, Ow);
        CUDA_CHECK(cudaGetLastError());
      }
      if (use_mk_dw) {
        const float *x_chunk = F(x) + size_t(n0) * Ci * H * W;
        LaunchNchwToNhwc(x_chunk, sx.fget(), cn, Ci, H * W, st);
        dim3 grid(Mcol, DivUp(Ci, 32));
        Im2Col3x3FromNhwcKernel<2>
            <<<grid, 288, 0, st>>>(sx.fget(), scol.fget(), Ci, H, W, Oh, Ow);
        CUDA_CHECK(cudaGetLastError());
        const float beta = (n0 == 0) ? 0.f : 1.f;
        SgemmFp32(bh, CUBLAS_OP_N, CUBLAS_OP_T, K, Co, Mcol, scol.fget(), K,
                  sdy.fget(), Co, beta, F(dw), K);
      }
    }
  }

  // Use independently selected cuDNN plans for the remaining gradients.

  auto h = GetHandle(x);
  if (nx && !dx && g == 1 && N >= 16) {
    dx = Make(x, img);
    auto &v9 = GetOrBuildV9Plan(h, 1, dx, w, dy, s, p, st);
    if (v9.valid) {
      ExecuteV9Plan(h, v9, dx, w, dy);
    } else {
      dx.reset();
    }
  }
  if (nw && !dw && g == 1 && N >= 16) {
    dw = Make(w, flt);
    auto &v9 = GetOrBuildV9Plan(h, 2, x, dw, dy, s, p, st);
    if (v9.valid) {
      ExecuteV9Plan(h, v9, x, dw, dy);
    } else {
      dw.reset();
    }
  }

  // Fallback cuDNN v7 for remaining cases (small N < 16 or groups > 1)
  const bool need_cudnn_dx = nx && !dx;
  const bool need_cudnn_dw = nw && !dw;
  if (need_cudnn_dx || need_cudnn_dw) {
    auto &a = Plan(h, x, w, s, p, g);
    Scratch scratch(x, std::max(need_cudnn_dx ? a.data : size_t(0),
                                need_cudnn_dw ? a.weight : size_t(0)));
    if (need_cudnn_dx) {
      dx = Make(x, img);
      DNN(cudnnConvolutionBackwardData(h, &kOne, a.filter, F(w), a.output,
                                       F(dy), a.conv, a.bwd, scratch.get(),
                                       a.data, &kZero, a.input, F(dx)));
    }
    if (need_cudnn_dw) {
      dw = Make(w, flt);
      DNN(cudnnConvolutionBackwardFilter(
          h, &kOne, a.input, F(x), a.output, F(dy), a.conv, a.filter_algo,
          scratch.get(), a.weight, &kZero, a.filter, F(dw)));
    }
  }
  compute_bias_grad();
  return {dx, dw, db};
}

Ts Conv2dBackward(T x, T w, T dy, int s, int p, int g, bool nx, bool nw,
                  bool nb) {
  return Conv2dBackwardImpl(x, w, dy, s, p, g, nx, nw, nb, nullptr);
}

Ts Conv2dBackwardAdd(T x, T w, T dy, int s, int p, bool nw, T prior) {
  return Conv2dBackwardImpl(x, w, dy, s, p, 1, true, nw, false, prior);
}

// ============================================================================
// BatchNorm2d + Fused BatchNorm2d + ReLU(6) + Counter
// ============================================================================

__global__ void EvalInv(const float *var, float *inv, int c, double eps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < c) inv[i] = rsqrtf(var[i] + float(eps));
}
__global__ void EvalGrad(const float *dy, const float *scale, const float *inv,
                         float *dx, int64_t n, int c, int spatial) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    int ch = i / spatial % c;
    dx[i] = dy[i] * scale[ch] * inv[ch];
  }
}

Ts BatchNorm2dForward(T x, T scale, T bias, T rm, T rv, bool train, double eps,
                      float momentum) {
  const auto &s = x->Dims();
  if (x->is_nhwc() &&
      (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) &&
      (s[1] % 8 == 0)) {
    if (x->Dtype() == DataType::kBFLOAT16) {
      return BatchNorm2dForwardNhwcLow16<__nv_bfloat16, false>(
          x, scale, bias, rm, rv, nullptr, train, eps, momentum, 0.f);
    }
    return BatchNorm2dForwardNhwcLow16<__half, false>(
        x, scale, bias, rm, rv, nullptr, train, eps, momentum, 0.f);
  }
  if (train && UseBnMoments(x))
    return OrderedBnForward<false>(x, scale, bias, rm, rv, nullptr, eps,
                                   momentum, 0.f);
  auto h = GetHandle(x);
  auto &bp = GetBnPlan(x);
  auto y = Make(x, s), mean = Make(x, {s[1]}), inv = Make(x, {s[1]});
  if (train) {
    CHECK_GT(s[0] * s[2] * s[3], 1);
    DNN(cudnnBatchNormalizationForwardTraining(
        h, CUDNN_BATCHNORM_SPATIAL, &kOne, &kZero, bp.img, F(x), bp.img, F(y),
        bp.ch, F(scale), F(bias), momentum, F(rm), F(rv), eps, F(mean),
        F(inv)));
  } else {
    mean->CopyFrom(rm);
    EvalInv<<<(s[1] + 255) / 256, 256, 0, Stream(x)>>>(F(rv), F(inv), s[1],
                                                       eps);
    CUDA_CHECK(cudaGetLastError());
    DNN(cudnnBatchNormalizationForwardInference(
        h, CUDNN_BATCHNORM_SPATIAL, &kOne, &kZero, bp.img, F(x), bp.img, F(y),
        bp.ch, F(scale), F(bias), F(rm), F(rv), eps));
  }
  return {y, mean, inv};
}

Ts BatchNorm2dBackward(T x, T scale, T mean, T inv, T dy, bool train,
                       double eps) {
  const auto &s = x->Dims();
  if (x->is_nhwc() &&
      (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) &&
      (s[1] % 8 == 0)) {
    if (x->Dtype() == DataType::kBFLOAT16) {
      return BatchNorm2dBackwardNhwcLow16<__nv_bfloat16, false>(
          x, scale, mean, inv, nullptr, dy, train);
    }
    return BatchNorm2dBackwardNhwcLow16<__half, false>(x, scale, mean, inv,
                                                       nullptr, dy, train);
  }
  const int N = static_cast<int>(s[0]), C = static_cast<int>(s[1]),
            S = static_cast<int>(s[2] * s[3]);
  if (train && CanUseOrderedBn(x, dy, N, S))
    return OrderedBnBackward<false>(x, dy, mean, inv, scale, nullptr, N, C, S,
                                    Stream(x));
  auto dx = Make(x, s), dw = Make(x, {C}), db = Make(x, {C});
  cudaStream_t st = Stream(x);

  auto h = GetHandle(x);
  auto &bp = GetBnPlan(x);
  DNN(cudnnBatchNormalizationBackward(h, CUDNN_BATCHNORM_SPATIAL, &kOne, &kZero,
                                      &kOne, &kZero, bp.img, F(x), bp.img,
                                      F(dy), bp.img, F(dx), bp.ch, F(scale),
                                      F(dw), F(db), eps, F(mean), F(inv)));
  if (!train) {
    EvalGrad<<<(x->NumElements() + 255) / 256, 256, 0, st>>>(
        F(dy), F(scale), F(inv), F(dx), x->NumElements(), C, S);
    CUDA_CHECK(cudaGetLastError());
  }
  return {dx, dw, db};
}

template <bool Activate>
Ts FusedBnAddForwardImpl(T x, T scale, T bias, T rm, T rv, T counter,
                         bool train, double eps, float momentum, float cap,
                         T skip) {
  const auto &s = x->Dims();
  if (x->is_nhwc() &&
      (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) &&
      (s[1] % 8 == 0)) {
    if (x->Dtype() == DataType::kBFLOAT16) {
      return BatchNorm2dForwardNhwcLow16<__nv_bfloat16, Activate>(
          x, scale, bias, rm, rv, counter, train, eps, momentum, cap, skip);
    }
    return BatchNorm2dForwardNhwcLow16<__half, Activate>(
        x, scale, bias, rm, rv, counter, train, eps, momentum, cap, skip);
  }
  const float *residual = skip ? F(skip) : nullptr;
  bool aligned = !(reinterpret_cast<uintptr_t>(residual) & 15);
  if (train && aligned && UseBnMoments(x))
    return OrderedBnForward<Activate>(x, scale, bias, rm, rv, counter, eps,
                                      momentum, cap, residual);
  auto bn = BatchNorm2dForward(x, scale, bias, rm, rv, train, eps, momentum);
  auto &y = bn[0];
  const int64_t n = y->NumElements();
  auto *ctr_ptr =
      (train && counter) ? static_cast<int64_t *>(counter->DataPtr()) : nullptr;
  cudaStream_t st = Stream(x);
  // Clamp in place, saving activation flags for the backward pass.
  // Eliminates both separate AddOne launch and intermediate activation buffer.
  if (aligned && n >= 4 && n % 4 == 0 &&
      (reinterpret_cast<uintptr_t>(y->DataPtr()) & 15) == 0) {
    auto mask = Activate ? std::make_shared<Tensor>(
                               Shape{n / 4}, DataType::kUINT8, x->GetDevice())
                         : nullptr;
    PtxClampInplaceCounterVec4<Activate>
        <<<DivUp(n >> 2, kThreads), kThreads, 0, st>>>(
            F(y), mask ? static_cast<uint8_t *>(mask->DataPtr()) : nullptr,
            ctr_ptr, n, cap, residual);
    if constexpr (Activate) bn.push_back(std::move(mask));
  } else {
    PtxClampInplaceCounterScalar<Activate>
        <<<DivUp(n, kThreads), kThreads, 0, st>>>(F(y), ctr_ptr, n, cap,
                                                  residual);
  }
  CUDA_CHECK(cudaGetLastError());
  return bn;
}

Ts FusedBnAddForward(T x, T scale, T bias, T rm, T rv, T counter, bool train,
                     double eps, float momentum, float cap, T skip,
                     bool activate) {
  auto run =
      activate ? FusedBnAddForwardImpl<true> : FusedBnAddForwardImpl<false>;
  return run(x, scale, bias, rm, rv, counter, train, eps, momentum, cap, skip);
}

Ts FusedBnReluForward(T x, T scale, T bias, T rm, T rv, T counter, bool train,
                      double eps, float momentum, float cap) {
  return FusedBnAddForwardImpl<true>(x, scale, bias, rm, rv, counter, train,
                                     eps, momentum, cap, nullptr);
}

// Process complete channel planes. Splitting the sample dimension here
// would change both Welford streams and the ordering of the gradient sums.
Ts BnDepthwiseForward(T x, T w, T scale, T bias, T rm, T rv, T counter,
                      int stride, double eps, float momentum, Ts post,
                      double post_eps, float post_momentum) {
  AlignVisionRead(x);
  AlignVisionRead(w);
  int n = x->Dims()[0], c = x->Dims()[1], side = x->Dims()[2];
  if (x->is_nhwc())
    return BnDepthwiseNhwc(x, w, scale, bias, rm, rv, counter, stride, eps,
                           momentum, post, post_eps, post_momentum);
  if (!post.empty() && stride == 1 && UseChannelDepthwise(n, side)) {
    auto y = Make(x, x->Dims()), z = Make(x, x->Dims()), mean = Make(x, {c}),
         inv = Make(x, {c}), mu = Make(x, {c}), iv = Make(x, {c});
    Scratch mask(x, z->NumElements() / 4);
    DepthwisePost after{F(y),
                        F(post[2]),
                        F(post[3]),
                        F(mu),
                        F(iv),
                        F(post[0]),
                        F(post[1]),
                        static_cast<int64_t *>(post[4]->DataPtr()),
                        static_cast<uint8_t *>(mask.get()),
                        post_momentum,
                        static_cast<float>(post_eps)};
    DispatchChannelDepthwise(n, side, [&]<int Side, int Steps>() {
      BnSingleDepthwise<Steps, Side><<<c, 512, 0, Stream(x)>>>(
          F(x), F(w), F(z), F(scale), F(bias), F(rm), F(rv), F(mean), F(inv),
          static_cast<int64_t *>(counter->DataPtr()), c, Side == 4 ? 2 : 3, 1,
          momentum, static_cast<float>(eps), after);
    });
    CUDA_CHECK(cudaGetLastError());
    return {y, mean, inv, bias, z, mu, iv, mask.buffer};
  }
  if (side != 32 || n < 128 || (n == 128 && (c <= 96 || post.empty())) ||
      (n > 128 && c <= 32)) {
    auto out = BnDepthwiseInput(x, w, scale, bias, rm, rv, counter, stride, eps,
                                momentum);
    if (post.empty()) return out;
    auto after =
        FusedBnReluForward(out[0], post[0], post[1], post[2], post[3], post[4],
                           true, post_eps, post_momentum, 6.f);
    return {after[0], out[1],   out[2],   out[3],
            out[0],   after[1], after[2], after[3]};
  }
  auto st = Stream(x);
  auto mean = Make(x, {c}), inv = Make(x, {c});
  auto z = Make(x, {n, c, side / stride, side / stride});
  T y, mu, iv;
  Scratch mask(x, post.empty() ? 0 : z->NumElements() / 4);
  if (!post.empty()) {
    CHECK_EQ(stride, 1);
    y = Make(x, z->Dims());
    mu = Make(x, {c});
    iv = Make(x, {c});
  }
  int group = DivUp(c, DivUp(c, n >= 256 ? 36 : 48));
  for (int first = 0; first < c; first += group) {
    int count = std::min(c - first, group);
    LaunchBnMoments(x, rm, rv, counter, mean, inv, eps, momentum, n, c, 1024,
                    st, first, count);
    BnParams params{F(mean) + first, F(inv) + first, F(scale) + first,
                    F(bias) + first};
    auto op = [&]<int S>() {
      constexpr int columns = 256 / (S * S);
      BnDepthwiseRow<32, S, true><<<dim3(count, n), columns, 0, st>>>(
          reinterpret_cast<const float4 *>(F(x)) + first * 256,
          F(w) + first * 9, reinterpret_cast<float4 *>(F(z)) + first * columns,
          params, c);
    };
    if (stride == 1)
      op.template operator()<1>();
    else
      op.template operator()<2>();
    CUDA_CHECK(cudaGetLastError());
    if (post.empty()) continue;
    LaunchBnMoments(z, post[2], post[3], post[4], mu, iv, post_eps,
                    post_momentum, n, c, 1024, st, first, count);
    BnStoreForward<true, true><<<dim3(count, n), 256, 0, st>>>(
        reinterpret_cast<const float4 *>(F(z)) + first * 256, F(mu) + first,
        F(iv) + first, F(post[0]) + first, F(post[1]) + first,
        reinterpret_cast<float4 *>(F(y)) + first * 256,
        static_cast<uint8_t *>(mask.get()) + first * 256, 8, c,
        z->NumElements() / 4, 6.f, nullptr);
    CUDA_CHECK(cudaGetLastError());
  }
  if (post.empty()) return {z, mean, inv, bias};
  return {y, mean, inv, bias, z, mu, iv, mask.buffer};
}

template <bool Residual>
Ts FusedBnReluBackwardImpl(T x, T scale, T mean, T inv, T y_act, T dy,
                           bool train, double eps, float cap) {
  const auto &s = x->Dims();
  if (x->is_nhwc() &&
      (x->Dtype() == DataType::kBFLOAT16 || x->Dtype() == DataType::kFLOAT16) &&
      (s[1] % 8 == 0)) {
    if (x->Dtype() == DataType::kBFLOAT16) {
      return BatchNorm2dBackwardNhwcLow16<__nv_bfloat16, true>(
          x, scale, mean, inv, y_act, dy, train, Residual, {}, cap == 6.f);
    }
    return BatchNorm2dBackwardNhwcLow16<__half, true>(
        x, scale, mean, inv, y_act, dy, train, Residual, {}, cap == 6.f);
  }
  const int N = static_cast<int>(s[0]), C = static_cast<int>(s[1]),
            S = static_cast<int>(s[2] * s[3]);
  cudaStream_t st = Stream(x);

  const uint8_t *mask = y_act->Dtype() == DataType::kUINT8
                            ? static_cast<const uint8_t *>(y_act->DataPtr())
                            : nullptr;

  if (train && mask && CanUseOrderedBn(x, dy, N, S)) {
    T dskip = Residual ? Make(x, s) : nullptr;
    auto grads = OrderedBnBackward<true>(x, dy, mean, inv, scale, mask, N, C, S,
                                         st, dskip ? F(dskip) : nullptr);
    if constexpr (Residual) grads.push_back(dskip);
    return grads;
  }
  auto dpre = Make(dy, dy->Dims());
  const int64_t n = dy->NumElements();
  if (mask && (reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dpre->DataPtr()) & 15) == 0) {
    ReluMaskVec4Kernel<<<DivUp(n >> 2, kThreads), kThreads, 0, st>>>(
        mask, F(dy), F(dpre), n >> 2);
  } else if (mask) {
    UnpackMaskScalarKernel<<<DivUp(n, kThreads), kThreads, 0, st>>>(mask, F(dy),
                                                                    F(dpre), n);
  } else {
    ReluMaskScalarKernel<<<DivUp(n, kThreads), kThreads, 0, st>>>(
        F(y_act), F(dy), F(dpre), n, cap);
  }
  CUDA_CHECK(cudaGetLastError());
  auto grads = BatchNorm2dBackward(x, scale, mean, inv, dpre, train, eps);
  if constexpr (Residual) grads.push_back(dpre);
  return grads;
}
Ts FusedBnAddBackward(T x, T scale, T mean, T inv, T activation, T dy,
                      bool train, double eps, float cap, bool activate) {
  if (activate)
    return FusedBnReluBackwardImpl<true>(x, scale, mean, inv, activation, dy,
                                         train, eps, cap);
  const auto &s = x->Dims();
  CHECK(!x->is_nhwc() || s[1] % 8 == 0);
  if (x->is_nhwc() && x->Dtype() == DataType::kBFLOAT16)
    return BatchNorm2dBackwardNhwcLow16<__nv_bfloat16, false>(
        x, scale, mean, inv, nullptr, dy, train, true);
  if (x->is_nhwc() && x->Dtype() == DataType::kFLOAT16)
    return BatchNorm2dBackwardNhwcLow16<__half, false>(
        x, scale, mean, inv, nullptr, dy, train, true);
  const int n = s[0], c = s[1], area = s[2] * s[3];
  auto skip = Make(x, s);
  Ts grads;
  if (train && CanUseOrderedBn(x, dy, n, area)) {
    grads = OrderedBnBackward<false>(x, dy, mean, inv, scale, nullptr, n, c,
                                     area, Stream(x), F(skip));
  } else {
    grads = BatchNorm2dBackward(x, scale, mean, inv, dy, train, eps);
    skip->CopyFrom(dy);
  }
  grads.push_back(skip);
  return grads;
}
}  // namespace
#define DNN_KERNEL(name) REGISTER_KERNEL(Device::DeviceType::kCUDA, name, name)
DNN_KERNEL(ImportVisionTuning)
DNN_KERNEL(ExportVisionTuning)
DNN_KERNEL(CastConvFilterNhwc)
DNN_KERNEL(CastConvWeights)
DNN_KERNEL(NchwFloat)
DNN_KERNEL(Conv2dForward)
DNN_KERNEL(Conv2dBackward)
DNN_KERNEL(Conv2dBackwardAdd)
DNN_KERNEL(Conv2dForwardSaveInput)
DNN_KERNEL(Conv2dBackwardSavedInput)
DNN_KERNEL(DepthwiseNormCount)
DNN_KERNEL(BnDepthwiseForward)
DNN_KERNEL(BnDepthwiseBackward)
DNN_KERNEL(BatchNorm2dForward)
DNN_KERNEL(BatchNorm2dBackward)
DNN_KERNEL(FusedBnReluForward)
DNN_KERNEL(FusedBnAddForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, FusedBnReluBackward,
                FusedBnReluBackwardImpl<false>)
DNN_KERNEL(FusedBnAddBackward)
#undef DNN_KERNEL
#undef DNN
}  // namespace infini_train::kernels::cuda
#endif
