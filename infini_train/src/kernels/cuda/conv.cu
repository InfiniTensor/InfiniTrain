// Conv2d CUDA backend.
//
// groups == 1 uses cuDNN's v8 backend graph API with a geometry-keyed plan
// cache (algorithm reference: TensorPlay p10
// src/backend/cuda/cudnn/ConvV8Kernels.cu, Apache-2.0). groups == in_channels
// uses dedicated depthwise kernels, because the cuDNN graph frontend has no
// group-count attribute. Contiguous NCHW FP32, FP16, and BF16 are supported;
// depthwise low-precision calls use FP32 accumulation and cast back.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#ifdef USE_CUDNN
#include <cudnn.h>
#include <cudnn_frontend.h>

namespace fe = cudnn_frontend;
#endif

namespace infini_train::kernels::cuda {
namespace {
cudaStream_t CurrentStream(const Device &device) {
  auto *stream = dynamic_cast<core::cuda::CudaStream *>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  CHECK_NE(stream, nullptr);
  return stream->cuda_stream();
}

struct ConvGeom {
  int64_t n, c, h, w, k, r, s, oh, ow;
  int64_t stride, padding, dilation, groups;
};

ConvGeom MakeGeom(const std::vector<int64_t> &input_dims,
                  const std::vector<int64_t> &weight_dims, int64_t stride,
                  int64_t padding, int64_t dilation, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(weight_dims.size(), 4);
  ConvGeom g;
  g.n = input_dims[0];
  g.c = input_dims[1];
  g.h = input_dims[2];
  g.w = input_dims[3];
  g.k = weight_dims[0];
  g.r = weight_dims[2];
  g.s = weight_dims[3];
  g.stride = stride;
  g.padding = padding;
  g.dilation = dilation;
  g.groups = groups;
  if (groups != 1) {
    CHECK_EQ(groups, g.c)
        << "CUDA grouped convolution requires depthwise groups";
    CHECK_EQ(g.k, g.c) << "CUDA depthwise convolution requires multiplier 1";
  }
  g.oh = (g.h + 2 * padding - dilation * (g.r - 1) - 1) / stride + 1;
  g.ow = (g.w + 2 * padding - dilation * (g.s - 1) - 1) / stride + 1;
  CHECK_GT(g.oh, 0);
  CHECK_GT(g.ow, 0);
  return g;
}

#ifdef USE_CUDNN
#define CUDNN_CHECK(call)                                                    \
  do {                                                                       \
    cudnnStatus_t status_ = (call);                                          \
    CHECK_EQ(status_, CUDNN_STATUS_SUCCESS) << cudnnGetErrorString(status_); \
  } while (0)

cudnnHandle_t &GetCudnnHandle(int device_index) {
  static std::mutex map_mutex;
  static std::unordered_map<int, cudnnHandle_t> handles;
  CHECK_GE(device_index, 0);
  std::lock_guard<std::mutex> lock(map_mutex);
  auto &handle = handles[device_index];
  if (handle == nullptr) {
    CUDNN_CHECK(cudnnCreate(&handle));
  }
  return handle;
}

std::mutex &HandleMutex(int device_index) {
  static std::mutex map_mutex;
  static std::unordered_map<int, std::unique_ptr<std::mutex>> mutexes;
  CHECK_GE(device_index, 0);
  std::lock_guard<std::mutex> lock(map_mutex);
  auto &entry = mutexes[device_index];
  if (!entry) {
    entry = std::make_unique<std::mutex>();
  }
  return *entry;
}

enum class ConvKind { kForward, kBackwardData, kBackwardFilter };

struct ConvPlanKey {
  ConvKind kind = ConvKind::kForward;
  int device_index = 0;
  DataType dtype = DataType::kFLOAT32;
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;
  int64_t k = 0;
  int64_t r = 0;
  int64_t s = 0;
  int64_t oh = 0;
  int64_t ow = 0;
  int64_t stride = 0;
  int64_t padding = 0;
  int64_t dilation = 0;
  int64_t groups = 0;

  bool operator==(const ConvPlanKey &) const = default;
};

struct ConvPlanKeyHash {
  size_t operator()(const ConvPlanKey &key) const {
    uint64_t h = static_cast<uint64_t>(static_cast<int>(key.kind));
    h = h * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(key.device_index);
    h = h * 0x9E3779B97F4A7C15ULL +
        static_cast<uint64_t>(static_cast<int>(key.dtype));
    for (int64_t v :
         {key.n, key.c, key.h, key.w, key.k, key.r, key.s, key.oh, key.ow,
          key.stride, key.padding, key.dilation, key.groups}) {
      h = (h ^ static_cast<uint64_t>(v)) * 0x9E3779B97F4A7C15ULL;
    }
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

ConvPlanKey MakePlanKey(ConvKind kind, const ConvGeom &g, int device_index,
                        DataType dtype) {
  return ConvPlanKey{kind,     device_index, dtype,      g.n,     g.c,  g.h,
                     g.w,      g.k,          g.r,        g.s,     g.oh, g.ow,
                     g.stride, g.padding,    g.dilation, g.groups};
}

struct ConvPlan {
  std::shared_ptr<fe::ExecutionPlan> plan;
  size_t workspace_size = 0;
};

fe::Tensor MakeTensorDesc(const std::array<int64_t, 4> &dims,
                          const std::array<int64_t, 4> &strides, int64_t id,
                          DataType dtype) {
  fe::DataType_t frontend_dtype = fe::DataType_t::FLOAT;
  if (dtype == DataType::kFLOAT16) {
    frontend_dtype = fe::DataType_t::HALF;
  } else if (dtype == DataType::kBFLOAT16) {
    frontend_dtype = fe::DataType_t::BFLOAT16;
  }
  return fe::TensorBuilder()
      .setDim(4, dims.data())
      .setStrides(4, strides.data())
      .setId(id)
      .setAlignment(8)
      .setDataType(frontend_dtype)
      .build();
}

std::array<int64_t, 4> NchwStrides(int64_t c, int64_t h, int64_t w) {
  return {c * h * w, h * w, w, 1};
}

void ExecutePlan(const ConvPlan &plan, const std::vector<void *> &data_ptrs,
                 const std::vector<int64_t> &uids, int device_index,
                 cudnnHandle_t handle, cudaStream_t stream);

std::vector<ConvPlan> BuildPlans(ConvKind kind, const ConvGeom &g,
                                 cudnnHandle_t handle, DataType dtype) {
  const std::array<int64_t, 4> xd = {g.n, g.c, g.h, g.w};
  const std::array<int64_t, 4> wd = {g.k, g.c / g.groups, g.r, g.s};
  const std::array<int64_t, 4> yd = {g.n, g.k, g.oh, g.ow};
  const auto xs = NchwStrides(g.c, g.h, g.w);
  const auto ws = NchwStrides(g.c / g.groups, g.r, g.s);
  const auto ys = NchwStrides(g.k, g.oh, g.ow);

  const int64_t sp[2] = {g.stride, g.stride};
  const int64_t pad[2] = {g.padding, g.padding};
  const int64_t dil[2] = {g.dilation, g.dilation};
  auto conv_desc = fe::ConvDescBuilder()
                       .setComputeType(CUDNN_DATA_FLOAT)
                       .setMathMode(CUDNN_CROSS_CORRELATION)
                       .setSpatialDimCount(2)
                       .setSpatialStride(2, sp)
                       .setPrePadding(2, pad)
                       .setPostPadding(2, pad)
                       .setDilation(2, dil)
                       .build();

  // Tensor_v8 / Operation_v8 are move-only with no default constructor, so
  // build each descriptor inside the branch that uses it.
  auto build_op = [&]() -> fe::Operation {
    if (kind == ConvKind::kForward) {
      auto x = MakeTensorDesc(xd, xs, 'x', dtype);
      auto w = MakeTensorDesc(wd, ws, 'w', dtype);
      auto y = MakeTensorDesc(yd, ys, 'y', dtype);
      return fe::OperationBuilder(
                 CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)
          .setxDesc(x)
          .setwDesc(w)
          .setyDesc(y)
          .setcDesc(conv_desc)
          .build();
    }
    if (kind == ConvKind::kBackwardData) {
      // dy is fed as 'x', dx is produced as 'y'; w stays 'w'.
      auto dy = MakeTensorDesc(yd, ys, 'x', dtype);
      auto w = MakeTensorDesc(wd, ws, 'w', dtype);
      auto dx = MakeTensorDesc(xd, xs, 'y', dtype);
      return fe::OperationBuilder(
                 CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR)
          .setwDesc(w)
          .setdyDesc(dy)
          .setdxDesc(dx)
          .setcDesc(conv_desc)
          .build();
    }
    // dy is 'y' and dw is 'w' (matching TensorPlay's wgrad variant pack).
    auto x = MakeTensorDesc(xd, xs, 'x', dtype);
    auto dy = MakeTensorDesc(yd, ys, 'y', dtype);
    auto dw = MakeTensorDesc(wd, ws, 'w', dtype);
    return fe::OperationBuilder(
               CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR)
        .setxDesc(x)
        .setdyDesc(dy)
        .setdwDesc(dw)
        .setcDesc(conv_desc)
        .build();
  };
  fe::Operation op = build_op();

  std::array<fe::Operation const *, 1> ops = {&op};
  auto op_graph = fe::OperationGraphBuilder()
                      .setHandle(handle)
                      .setOperationGraph(ops.size(), ops.data())
                      .build();
  std::vector<ConvPlan> plans;
  const auto append_plans = [&](cudnnBackendHeurMode_t mode) {
    auto heuristics = fe::EngineHeuristicsBuilder()
                          .setOperationGraph(op_graph)
                          .setHeurMode(mode)
                          .build();
    auto &configs =
        heuristics.getEngineConfig(heuristics.getEngineConfigCount());
    for (auto &config : configs) {
      auto descriptor = config->get_backend_descriptor();
      // Match the PyTorch FP32 reference with cuDNN TF32 disabled, and avoid
      // nondeterministic/reduced-precision engines so repeated runs select the
      // same numerical schedule for a given geometry.
      if (dtype == DataType::kFLOAT32 &&
          (fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS>(
               descriptor) ||
           fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_TENSOR_CORE>(descriptor) ||
           fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC>(
               descriptor) ||
           fe::hasNumericalNote<
               CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION>(descriptor))) {
        continue;
      }
      auto plan = fe::ExecutionPlanBuilder()
                      .setHandle(handle)
                      .setEngineConfig(config)
                      .build();
      if (plan.get_status() == CUDNN_STATUS_SUCCESS) {
        ConvPlan cp;
        cp.plan = std::make_shared<fe::ExecutionPlan>(std::move(plan));
        cp.workspace_size = static_cast<size_t>(cp.plan->getWorkspaceSize());
        plans.push_back(std::move(cp));
      }
    }
  };
  append_plans(CUDNN_HEUR_MODE_A);
  if (plans.empty()) {
    append_plans(CUDNN_HEUR_MODE_FALLBACK);
  }
  CHECK(!plans.empty())
      << "Failed to build an FP32 cuDNN conv2d execution plan";
  return plans;
}

ConvPlan GetPlan(ConvKind kind, const ConvGeom &g, int device_index,
                 cudnnHandle_t handle, DataType dtype) {
  const ConvPlanKey key = MakePlanKey(kind, g, device_index, dtype);
  static std::mutex mutex;
  static std::unordered_map<ConvPlanKey, ConvPlan, ConvPlanKeyHash> cache;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    }
  }
  std::vector<ConvPlan> plans = BuildPlans(kind, g, handle, dtype);
  // Keep cuDNN's first deterministic heuristic plan, which matches PyTorch's
  // deterministic FP32 cuDNN schedule bitwise for every geometry tested. Timing
  // alternative deterministic engines was evaluated and rejected: several
  // batch>=32 / 64x64 configurations selected plans whose small gradient
  // differences were amplified past the 5-step loss threshold (and the choice
  // could depend on transient GPU load).
  //
  // Backward-filter exceptions for dense 3x3 convolutions, chosen by static
  // plan tags (never runtime timing, so selection cannot drift with GPU load):
  //  * When the heuristic ranks the huge-workspace FFT engine (`eng18`) first
  //    at small batch, prefer the deterministic direct GEMM engine (`eng1`,
  //    tile knob 6), which is several times faster with the same FP32 result
  //    up to reduction order.
  //  * For the same `eng1` engine, prefer tile knob 6 over knob 3; cuDNN knobs
  //    are performance-only and do not change the computed function.
  // Pointwise (1x1) plans stay on cuDNN's first deterministic heuristic plan
  // to keep MobileNetV2's multi-step numerical behavior unchanged.
  ConvPlan best = plans.front();
  if (kind == ConvKind::kBackwardFilter && g.r == 3 && g.s == 3 &&
      g.groups == 1) {
    const std::string &first_tag = plans.front().plan->getTag();
    const bool first_is_fft = first_tag.rfind("eng18_", 0) == 0;
    const bool first_is_eng1_k3 = first_tag.rfind("eng1_k2=3", 0) == 0;
    if (first_is_fft || first_is_eng1_k3) {
      for (const auto &candidate : plans) {
        if (candidate.plan->getTag().rfind("eng1_k2=6", 0) == 0) {
          best = candidate;
          break;
        }
      }
    }
  }
  std::lock_guard<std::mutex> lock(mutex);
  cache[key] = best;
  return best;
}

void ExecutePlan(const ConvPlan &plan, const std::vector<void *> &data_ptrs,
                 const std::vector<int64_t> &uids, int /*device_index*/,
                 cudnnHandle_t handle, cudaStream_t stream) {
  void *workspace = nullptr;
  if (plan.workspace_size > 0) {
    CUDA_CHECK(cudaMallocAsync(&workspace, plan.workspace_size, stream));
  }
  auto pack = fe::VariantPackBuilder()
                  .setWorkspacePointer(workspace)
                  .setDataPointers(static_cast<int64_t>(data_ptrs.size()),
                                   const_cast<void **>(data_ptrs.data()))
                  .setUids(static_cast<int64_t>(uids.size()), uids.data())
                  .build();
  CUDNN_CHECK(cudnnBackendExecute(handle, plan.plan->get_raw_desc(),
                                  pack.get_raw_desc()));
  if (workspace != nullptr) {
    CUDA_CHECK(cudaFreeAsync(workspace, stream));
  }
}

std::shared_ptr<Tensor> CudnnConv(ConvKind kind, const ConvGeom &g,
                                  const Device &device, void *ptr0, void *ptr1,
                                  void *ptr2, DataType dtype) {
  core::DeviceGuard device_guard(device);
  std::lock_guard<std::mutex> lock(HandleMutex(device.index()));
  auto &handle = GetCudnnHandle(device.index());
  const auto stream = CurrentStream(device);
  CUDNN_CHECK(cudnnSetStream(handle, stream));
  const std::vector<void *> ptrs = {ptr0, ptr1, ptr2};
  std::vector<int64_t> uids;
  if (kind == ConvKind::kForward) {
    uids = {'x', 'w', 'y'};
  } else if (kind == ConvKind::kBackwardData) {
    uids = {'x', 'w', 'y'};
  } else {
    uids = {'x', 'y', 'w'};
  }
  const auto plan = GetPlan(kind, g, device.index(), handle, dtype);
  ExecutePlan(plan, ptrs, uids, device.index(), handle, stream);
  return nullptr;
}
#else
// Zero-cuDNN fallback kernels for dense (groups == 1) Conv2d:
// im2col + cuBLAS GEMM, with a zero-copy path for 1x1 stride-1 padding-0.
template <typename T>
__global__ void Im2ColBatchedKernel(const T *__restrict__ input,
                                    T *__restrict__ col, int64_t n, int64_t c,
                                    int64_t h, int64_t w, int64_t r, int64_t s,
                                    int64_t oh, int64_t ow, int64_t stride,
                                    int64_t padding, int64_t dilation) {
  const int64_t c_col = c * r * s;
  const int64_t spatial = oh * ow;
  const int64_t total = n * c_col * spatial;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t sp = idx % spatial;
  const int64_t rem = idx / spatial;
  const int64_t col_ch = rem % c_col;
  const int64_t batch = rem / c_col;

  const int64_t ks = col_ch % s;
  const int64_t kr = (col_ch / s) % r;
  const int64_t ch = col_ch / (r * s);

  const int64_t oh_idx = sp / ow;
  const int64_t ow_idx = sp % ow;
  const int64_t ih = oh_idx * stride - padding + kr * dilation;
  const int64_t iw = ow_idx * stride - padding + ks * dilation;
  if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
    col[idx] = input[((batch * c + ch) * h + ih) * w + iw];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Packs [N, C, M] -> [C, N * M] so weight gradients run as one single GEMM.
template <typename T>
__global__ void TransposeNcmToCnmKernel(const T *__restrict__ src,
                                        T *__restrict__ dst, int64_t n,
                                        int64_t c, int64_t m) {
  const int64_t total = n * c * m;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t mi = idx % m;
  const int64_t rem = idx / m;
  const int64_t ci = rem % c;
  const int64_t ni = rem / c;
  dst[(ci * n + ni) * m + mi] = src[idx];
}

// Deterministic atomic-free Col2Im: one thread per input element (n, c, h, w).
template <typename T>
__global__ void Col2ImBatchedKernel(const T *__restrict__ col,
                                    T *__restrict__ grad_input, int64_t n,
                                    int64_t c, int64_t h, int64_t w, int64_t r,
                                    int64_t s, int64_t oh, int64_t ow,
                                    int64_t stride, int64_t padding,
                                    int64_t dilation) {
  const int64_t total = n * c * h * w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t iw = idx % w;
  const int64_t rem1 = idx / w;
  const int64_t ih = rem1 % h;
  const int64_t rem2 = rem1 / h;
  const int64_t ch = rem2 % c;
  const int64_t batch = rem2 / c;

  const int64_t c_col = c * r * s;
  const int64_t spatial = oh * ow;
  const T *col_batch = col + batch * c_col * spatial;
  float sum = 0.0f;
  for (int64_t kr = 0; kr < r; ++kr) {
    const int64_t hn = ih + padding - kr * dilation;
    if (hn < 0 || hn % stride != 0) {
      continue;
    }
    const int64_t oh_idx = hn / stride;
    if (oh_idx >= oh) {
      continue;
    }
    for (int64_t ks = 0; ks < s; ++ks) {
      const int64_t wn = iw + padding - ks * dilation;
      if (wn < 0 || wn % stride != 0) {
        continue;
      }
      const int64_t ow_idx = wn / stride;
      if (ow_idx >= ow) {
        continue;
      }
      const int64_t col_ch = (ch * r + kr) * s + ks;
      sum += common::cuda::Cast<float>(
          col_batch[col_ch * spatial + oh_idx * ow + ow_idx]);
    }
  }
  grad_input[idx] = common::cuda::Cast<T>(sum);
}

void GemmConvForward(const std::shared_ptr<Tensor> &input,
                     const std::shared_ptr<Tensor> &weight,
                     const std::shared_ptr<Tensor> &output, const ConvGeom &g,
                     cudaStream_t stream) {
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  const int64_t c_col = g.c * g.r * g.s;
  const int64_t spatial = g.oh * g.ow;
  const bool is_1x1_unit =
      g.r == 1 && g.s == 1 && g.stride == 1 && g.padding == 0;
  std::shared_ptr<Tensor> col = input;
  if (!is_1x1_unit) {
    col = std::make_shared<Tensor>(std::vector<int64_t>{g.n, c_col, spatial},
                                   dtype, device);
    const int64_t total = g.n * c_col * spatial;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Im2ColBatchedKernel<T><<<(total + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(col->DataPtr()), g.n, g.c, g.h, g.w, g.r, g.s,
              g.oh, g.ow, g.stride, g.padding, g.dilation);
        },
        "CUDA Im2ColBatched");
  }
  GemmParams p;
  p.trans_a = GemmTranspose::kNoTranspose;
  p.trans_b = GemmTranspose::kNoTranspose;
  p.m = static_cast<int>(spatial);
  p.n = static_cast<int>(g.k);
  p.k = static_cast<int>(c_col);
  p.A = col->DataPtr();
  p.lda = static_cast<int>(spatial);
  p.B = weight->DataPtr();
  p.ldb = static_cast<int>(c_col);
  p.C = output->DataPtr();
  p.ldc = static_cast<int>(spatial);
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.batch_count = static_cast<int>(g.n);
  if (g.n > 1) {
    p.stride_a = static_cast<long long>(c_col) * spatial;
    p.stride_b = 0;
    p.stride_c = static_cast<long long>(g.k) * spatial;
  }
  p.input_dtype = dtype;
  p.output_dtype = dtype;
  Gemm(device, p);
}

void GemmConvBackwardInput(const std::shared_ptr<Tensor> &weight,
                           const std::shared_ptr<Tensor> &grad_output,
                           const std::shared_ptr<Tensor> &grad_input,
                           const ConvGeom &g, cudaStream_t stream) {
  const auto device = grad_output->GetDevice();
  const auto dtype = grad_output->Dtype();
  const int64_t c_col = g.c * g.r * g.s;
  const int64_t spatial = g.oh * g.ow;
  const bool is_1x1_unit =
      g.r == 1 && g.s == 1 && g.stride == 1 && g.padding == 0;
  std::shared_ptr<Tensor> col_grad =
      is_1x1_unit
          ? grad_input
          : std::make_shared<Tensor>(std::vector<int64_t>{g.n, c_col, spatial},
                                     dtype, device);
  GemmParams p;
  p.trans_a = GemmTranspose::kNoTranspose;
  p.trans_b = GemmTranspose::kTranspose;
  p.m = static_cast<int>(spatial);
  p.n = static_cast<int>(c_col);
  p.k = static_cast<int>(g.k);
  p.A = grad_output->DataPtr();
  p.lda = static_cast<int>(spatial);
  p.B = weight->DataPtr();
  p.ldb = static_cast<int>(c_col);
  p.C = col_grad->DataPtr();
  p.ldc = static_cast<int>(spatial);
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.batch_count = static_cast<int>(g.n);
  if (g.n > 1) {
    p.stride_a = static_cast<long long>(g.k) * spatial;
    p.stride_b = 0;
    p.stride_c = static_cast<long long>(c_col) * spatial;
  }
  p.input_dtype = dtype;
  p.output_dtype = dtype;
  Gemm(device, p);

  if (!is_1x1_unit) {
    const int64_t total = g.n * g.c * g.h * g.w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Col2ImBatchedKernel<T><<<(total + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(col_grad->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), g.n, g.c, g.h, g.w, g.r,
              g.s, g.oh, g.ow, g.stride, g.padding, g.dilation);
        },
        "CUDA Col2ImBatched");
  }
}

void GemmConvBackwardWeight(const std::shared_ptr<Tensor> &input,
                            const std::shared_ptr<Tensor> &grad_output,
                            const std::shared_ptr<Tensor> &grad_weight,
                            const ConvGeom &g, cudaStream_t stream) {
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  const int64_t c_col = g.c * g.r * g.s;
  const int64_t spatial = g.oh * g.ow;
  const int64_t nm = g.n * spatial;
  const bool is_1x1_unit =
      g.r == 1 && g.s == 1 && g.stride == 1 && g.padding == 0;

  std::shared_ptr<Tensor> col = input;
  if (!is_1x1_unit) {
    col = std::make_shared<Tensor>(std::vector<int64_t>{g.n, c_col, spatial},
                                   dtype, device);
    const int64_t total = g.n * c_col * spatial;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Im2ColBatchedKernel<T><<<(total + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(col->DataPtr()), g.n, g.c, g.h, g.w, g.r, g.s,
              g.oh, g.ow, g.stride, g.padding, g.dilation);
        },
        "CUDA Im2ColBatched");
  }

  std::shared_ptr<Tensor> col_cnm = col;
  std::shared_ptr<Tensor> dy_knm = grad_output;
  if (g.n > 1) {
    col_cnm = std::make_shared<Tensor>(std::vector<int64_t>{c_col, nm}, dtype,
                                       device);
    dy_knm =
        std::make_shared<Tensor>(std::vector<int64_t>{g.k, nm}, dtype, device);
    const int64_t col_total = g.n * c_col * spatial;
    const int64_t dy_total = g.n * g.k * spatial;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          TransposeNcmToCnmKernel<T>
              <<<(col_total + 255) / 256, 256, 0, stream>>>(
                  static_cast<const T *>(col->DataPtr()),
                  static_cast<T *>(col_cnm->DataPtr()), g.n, c_col, spatial);
          TransposeNcmToCnmKernel<T>
              <<<(dy_total + 255) / 256, 256, 0, stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(dy_knm->DataPtr()), g.n, g.k, spatial);
        },
        "CUDA TransposeNcmToCnm");
  }

  GemmParams p;
  p.trans_a = GemmTranspose::kTranspose;
  p.trans_b = GemmTranspose::kNoTranspose;
  p.m = static_cast<int>(c_col);
  p.n = static_cast<int>(g.k);
  p.k = static_cast<int>(nm);
  p.A = col_cnm->DataPtr();
  p.lda = static_cast<int>(nm);
  p.B = dy_knm->DataPtr();
  p.ldb = static_cast<int>(nm);
  p.C = grad_weight->DataPtr();
  p.ldc = static_cast<int>(c_col);
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.batch_count = 1;
  p.input_dtype = dtype;
  p.output_dtype = dtype;
  Gemm(device, p);
}
#endif

// ------------------------- bias kernels -------------------------

__global__ void AddBiasKernel(float *output, const float *bias,
                              int64_t channels, int64_t spatial,
                              int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  output[idx] += bias[(idx / spatial) % channels];
}

__global__ void BiasGradKernel(const float *grad_output, float *grad_bias,
                               int channels, int spatial, int batch) {
  const int channel = blockIdx.x;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (int n = 0; n < batch; ++n) {
    const float *src =
        grad_output + (static_cast<int64_t>(n) * channels + channel) * spatial;
    for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
      sum += src[i];
    }
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    grad_bias[channel] = partial[0];
  }
}

void AddBias(const std::shared_ptr<Tensor> &output,
             const std::shared_ptr<Tensor> &bias, const ConvGeom &g,
             cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(g.n) * g.k * g.oh * g.ow;
  AddBiasKernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<float *>(output->DataPtr()),
      static_cast<const float *>(bias->DataPtr()), g.k, g.oh * g.ow, total);
}

// ------------------------- depthwise kernels -------------------------
// Vectorized depthwise kernels (algorithm reference: TensorPlay p10
// src/backend/cuda/DepthwiseConv2dKernels.cu, Apache-2.0). One thread covers
// VEC adjacent output columns so a row is read once and reused across taps; the
// filter taps stay in registers and the bias starts the accumulator. The tap
// count and stride are template parameters so the inner loops unroll.

constexpr int kDepthwiseThreads = 256;
constexpr int kDepthwiseWarpSize = 32;
constexpr int kMaxDepthwiseTaps = 64;

// Forward: one thread per VEC adjacent output columns.
template <int KS, int VEC>
__global__ void DepthwiseForwardKernel(const float *__restrict__ input,
                                       const float *__restrict__ weight,
                                       const float *__restrict__ bias,
                                       float *__restrict__ output, int H, int W,
                                       int OH, int OW, int C, int R, int S,
                                       int sh, int sw, int ph, int pw, int dh,
                                       int dw, bool has_bias) {
  const int kh = (KS != 0) ? KS : R;
  const int kw = (KS != 0) ? KS : S;
  const int taps = kh * kw;
  const int out_channel = blockIdx.y;
  const int in_plane = H * W;
  const int out_plane = OH * OW;
  const int cols = (OW + VEC - 1) / VEC;
  const bool unit_step = sw == 1 && dw == 1;

  float wreg[kMaxDepthwiseTaps];
#pragma unroll
  for (int t = 0; t < taps; ++t) {
    wreg[t] = weight[static_cast<int64_t>(out_channel) * taps + t];
  }
  const float bias_value = has_bias ? bias[out_channel] : 0.0f;
  const int64_t plane = static_cast<int64_t>(blockIdx.z) * C + out_channel;
  const float *x = input + plane * in_plane;
  float *y = output + plane * out_plane;

  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < OH * cols;
       g += blockDim.x * gridDim.x) {
    const int oh = g / cols;
    const int ow0 = (g - oh * cols) * VEC;
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = bias_value;
#pragma unroll
    for (int r = 0; r < kh; ++r) {
      const int hi = oh * sh + r * dh - ph;
      if (hi < 0 || hi >= H) continue;
      const float *xrow = x + hi * W;
      const int base = ow0 - pw;
      if (KS != 0 && unit_step && base >= 0 && base + VEC + (KS - 2) < W) {
        float xv[VEC + KS];
#pragma unroll
        for (int t = 0; t < VEC + KS - 1; ++t) xv[t] = xrow[base + t];
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
#pragma unroll
          for (int s = 0; s < KS; ++s) acc[j] += wreg[r * KS + s] * xv[j + s];
        }
      } else if (KS != 0 && unit_step) {
        float xv[VEC + KS];
#pragma unroll
        for (int t = 0; t < VEC + KS - 1; ++t) {
          const int i = base + t;
          xv[t] = (i >= 0 && i < W) ? xrow[i] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
#pragma unroll
          for (int s = 0; s < KS; ++s) acc[j] += wreg[r * KS + s] * xv[j + s];
        }
      } else {
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          const int ow = ow0 + j;
          if (ow >= OW) continue;
#pragma unroll
          for (int s = 0; s < kw; ++s) {
            const int wi = (ow * sw + s * dw) - pw;
            if (wi < 0 || wi >= W) continue;
            acc[j] += wreg[r * kw + s] * xrow[wi];
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int ow = ow0 + j;
      if (ow < OW) y[oh * OW + ow] = acc[j];
    }
  }
}

// Small stride-2 feature maps pack multiple channels into a block.
__global__ void Depthwise3x3Stride2SmallForward(
    const float *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, float *__restrict__ output, int h, int w,
    int oh, int ow, int channels, int64_t total) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) {
    return;
  }
  const int spatial = oh * ow;
  const int64_t plane = i / spatial;
  const int position = i % spatial;
  const int channel = plane % channels;
  const int top = (position / ow) * 2 - 1;
  const int left = (position % ow) * 2 - 1;
  const auto *image = input + plane * h * w;
  const auto *filter = weight + channel * 9;
  float sum = bias ? bias[channel] : 0.0f;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int row = top + r;
    if (row >= 0 && row < h) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const int col = left + c;
        if (col >= 0 && col < w) {
          sum += image[row * w + col] * filter[r * 3 + c];
        }
      }
    }
  }
  output[i] = sum;
}

// One thread per input site: accumulate every tap whose placement lands on it.
template <int KS, int STRIDE>
__global__ void DepthwiseInputGradKernel(const float *__restrict__ grad_output,
                                         const float *__restrict__ weight,
                                         float *__restrict__ grad_input, int H,
                                         int W, int OH, int OW, int C, int R,
                                         int S, int sh, int sw, int ph, int pw,
                                         int dh, int dw) {
  const int kh = (KS != 0) ? KS : R;
  const int kw = (KS != 0) ? KS : S;
  const int stride_h = (STRIDE != 0) ? STRIDE : sh;
  const int stride_w = (STRIDE != 0) ? STRIDE : sw;
  const int in_plane = H * W;
  const int n = blockIdx.y;
  const int total = C * in_plane;
  const float *dy_batch = grad_output + static_cast<int64_t>(n) * C * OH * OW;
  float *dx_batch = grad_input + static_cast<int64_t>(n) * total;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < total;
       j += blockDim.x * gridDim.x) {
    const int c = j / in_plane;
    const int rem = j - c * in_plane;
    const int h = rem / W;
    const int w = rem - h * W;
    const float *taps = weight + static_cast<int64_t>(c) * R * S;
    const float *dy = dy_batch + static_cast<int64_t>(c) * OH * OW;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kh; ++r) {
      const int hn = h + ph - r * dh;
      if (hn % stride_h != 0) continue;
      const int ho = hn / stride_h;
      if (ho < 0 || ho >= OH) continue;
      const float *tap_row = taps + r * S;
      const float *dy_row = dy + static_cast<int64_t>(ho) * OW;
#pragma unroll
      for (int s = 0; s < kw; ++s) {
        const int wn = w + pw - s * dw;
        if (wn % stride_w != 0) continue;
        const int wo = wn / stride_w;
        if (wo < 0 || wo >= OW) continue;
        acc += tap_row[s] * dy_row[wo];
      }
    }
    dx_batch[j] = acc;
  }
}

// One block per weight element (out_channel, kH, kW), matching the reduction
// order of PyTorch's conv_depthwise2d_grad_weight_kernel: a warp per batch item
// strides over output pixels, then the block combines warp partials with the
// same shuffle-down / shared-memory tree. This keeps depthwise weight gradients
// bitwise-aligned with the PyTorch CUDA reference.
__global__ void DepthwiseWeightGradKernel(
    const float *__restrict__ grad_output, const float *__restrict__ input,
    float *__restrict__ grad_weight, int batch, int H, int W, int OH, int OW,
    int C, int R, int S, int sh, int sw, int ph, int pw, int dh, int dw) {
  const int bidx = blockIdx.x;
  const int kw = bidx % S;
  const int kh = (bidx / S) % R;
  const int ch = bidx / (R * S);
  const int lane = threadIdx.x % kDepthwiseWarpSize;
  const int warp = threadIdx.x / kDepthwiseWarpSize;
  const int nwarps = blockDim.x / kDepthwiseWarpSize;
  const int image_elements = OH * OW;
  float grad = 0.0f;
  for (int n = warp; n < batch; n += nwarps) {
    const float *dy =
        grad_output + (static_cast<int64_t>(n) * C + ch) * image_elements;
    const float *x = input + (static_cast<int64_t>(n) * C + ch) * H * W;
    for (int idx = lane; idx < image_elements; idx += kDepthwiseWarpSize) {
      const int go_w = idx % OW;
      const int go_h = idx / OW;
      const int i_w = go_w * sw + kw * dw - pw;
      const int i_h = go_h * sh + kh * dh - ph;
      if (i_w >= 0 && i_h >= 0 && i_w < W && i_h < H) {
        grad += x[i_h * W + i_w] * dy[idx];
      }
    }
  }
  for (int offset = kDepthwiseWarpSize / 2; offset > 0; offset >>= 1) {
    grad += __shfl_down_sync(0xffffffffu, grad, offset);
  }
  __shared__ float shared[8];
  if (lane == 0) {
    shared[warp] = grad;
  }
  __syncthreads();
  float total = threadIdx.x < nwarps ? shared[lane] : 0.0f;
  if (warp == 0) {
    for (int offset = kDepthwiseWarpSize / 2; offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, offset);
    }
  }
  if (threadIdx.x == 0) {
    grad_weight[bidx] = total;
  }
}

// Multi-tap 3x3 depthwise weight-gradient kernel for 32x32 vision feature
// maps. Every tap keeps exactly the original warp-per-batch, lane-strided
// reduction order so the result stays bitwise aligned with PyTorch, while one
// block handles TPB taps of one channel. This avoids launching up to C*9 tiny
// blocks for the 1x1/2x2 feature maps late in MobileNetV2, where block launch
// and redundant input reads dominated the gradient cost.
template <int TPB>
__global__ void DepthwiseWeightGrad3x3MultiTapKernel(
    const float *__restrict__ grad_output, const float *__restrict__ input,
    float *__restrict__ grad_weight, int batch, int H, int W, int OH, int OW,
    int C, int sh, int sw, int ph, int pw) {
  constexpr int kGroups = 9 / TPB;
  const int bidx = blockIdx.x;
  const int channel = bidx / kGroups;
  const int tap_base = (bidx - channel * kGroups) * TPB;
  const int lane = threadIdx.x & (kDepthwiseWarpSize - 1);
  const int warp = threadIdx.x / kDepthwiseWarpSize;
  const int nwarps = blockDim.x / kDepthwiseWarpSize;
  const int spatial = OH * OW;
  const int ow_shift = __ffs(OW) - 1;
  const int col = lane & (OW - 1);
  const int row_start = lane >> ow_shift;
  const int row_step = kDepthwiseWarpSize >> ow_shift;

  float grad[TPB];
#pragma unroll
  for (int t = 0; t < TPB; ++t) {
    grad[t] = 0.0f;
  }

  int iw[TPB];
#pragma unroll
  for (int t = 0; t < TPB; ++t) {
    const int tap = tap_base + t;
    const int kw = tap % 3;
    iw[t] = col * sw + kw - pw;
  }

  for (int n = warp; n < batch; n += nwarps) {
    const float *dy =
        grad_output + (static_cast<int64_t>(n) * C + channel) * spatial;
    const float *x = input + (static_cast<int64_t>(n) * C + channel) * H * W;
    for (int go_h = row_start; go_h < OH; go_h += row_step) {
      const int idx = go_h * OW + col;
      const float dyv = dy[idx];
#pragma unroll
      for (int t = 0; t < TPB; ++t) {
        if (iw[t] < 0 || iw[t] >= W) {
          continue;
        }
        const int tap = tap_base + t;
        const int kh = tap / 3;
        const int ih = go_h * sh + kh - ph;
        if (ih >= 0 && ih < H) {
          grad[t] += x[ih * W + iw[t]] * dyv;
        }
      }
    }
  }

  __shared__ float shared[TPB][8];
#pragma unroll
  for (int t = 0; t < TPB; ++t) {
    for (int offset = kDepthwiseWarpSize / 2; offset > 0; offset >>= 1) {
      grad[t] += __shfl_down_sync(0xffffffffu, grad[t], offset);
    }
    if (lane == 0) {
      shared[t][warp] = grad[t];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < TPB; ++t) {
      float total = lane < nwarps ? shared[t][lane] : 0.0f;
      for (int offset = kDepthwiseWarpSize / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, offset);
      }
      if (lane == 0) {
        grad_weight[channel * 9 + tap_base + t] = total;
      }
    }
  }
}

std::shared_ptr<Tensor> DepthwiseForward(const std::shared_ptr<Tensor> &input,
                                         const std::shared_ptr<Tensor> &weight,
                                         const std::shared_ptr<Tensor> &bias,
                                         const ConvGeom &g,
                                         cudaStream_t stream) {
  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{g.n, g.k, g.oh, g.ow},
                               DataType::kFLOAT32, input->GetDevice());
  const int ow = static_cast<int>(g.ow);
  const int oh = static_cast<int>(g.oh);
  if (oh * ow <= 32 && g.r == 3 && g.s == 3 && g.stride == 2 &&
      g.padding == 1 && g.dilation == 1) {
    constexpr int threads = 128;
    const int64_t total = output->NumElements();
    Depthwise3x3Stride2SmallForward<<<(total + threads - 1) / threads, threads,
                                      0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
        static_cast<float *>(output->DataPtr()), static_cast<int>(g.h),
        static_cast<int>(g.w), oh, ow, static_cast<int>(g.c), total);
    return output;
  }
  const int vec = ow >= 14 ? 7 : (ow >= 4 ? 4 : 2);
  const int group_count = oh * ((ow + vec - 1) / vec);
  const int threads = group_count >= 256 ? 256 : group_count >= 128 ? 128 : 32;
  const dim3 grid(static_cast<unsigned>((group_count + threads - 1) / threads),
                  static_cast<unsigned>(g.k), static_cast<unsigned>(g.n));
  const int R = static_cast<int>(g.r), S = static_cast<int>(g.s);
  const int sh = static_cast<int>(g.stride), sw = static_cast<int>(g.stride);
  const int ph = static_cast<int>(g.padding), pw = static_cast<int>(g.padding);
  const int dh = static_cast<int>(g.dilation),
            dw = static_cast<int>(g.dilation);
  const bool has_bias = bias != nullptr;
  auto launch = [&](auto ks, auto vec_ic) {
    constexpr int KS = decltype(ks)::value;
    constexpr int VEC = decltype(vec_ic)::value;
    DepthwiseForwardKernel<KS, VEC><<<grid, threads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        has_bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
        static_cast<float *>(output->DataPtr()), static_cast<int>(g.h),
        static_cast<int>(g.w), oh, ow, static_cast<int>(g.c), R, S, sh, sw, ph,
        pw, dh, dw, has_bias);
  };
  auto pick_vec = [&](auto ks) {
    constexpr int KS = decltype(ks)::value;
    if (vec == 7)
      launch(std::integral_constant<int, KS>{},
             std::integral_constant<int, 7>{});
    else if (vec == 4)
      launch(std::integral_constant<int, KS>{},
             std::integral_constant<int, 4>{});
    else
      launch(std::integral_constant<int, KS>{},
             std::integral_constant<int, 2>{});
  };
  if (R == 7 && S == 7)
    pick_vec(std::integral_constant<int, 7>{});
  else if (R == 5 && S == 5)
    pick_vec(std::integral_constant<int, 5>{});
  else if (R == 3 && S == 3)
    pick_vec(std::integral_constant<int, 3>{});
  else if (R == 1 && S == 1)
    pick_vec(std::integral_constant<int, 1>{});
  else
    launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
  return output;
}

std::shared_ptr<Tensor> DepthwiseBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const ConvGeom &g,
    cudaStream_t stream) {
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                             grad_output->GetDevice());
  const int in_plane = static_cast<int>(g.h * g.w);
  const dim3 grid(
      static_cast<unsigned>((g.c * in_plane + kDepthwiseThreads - 1) /
                            kDepthwiseThreads),
      static_cast<unsigned>(g.n));
  const int R = static_cast<int>(g.r), S = static_cast<int>(g.s);
  const int sh = static_cast<int>(g.stride), sw = static_cast<int>(g.stride);
  const int ph = static_cast<int>(g.padding), pw = static_cast<int>(g.padding);
  const int dh = static_cast<int>(g.dilation),
            dw = static_cast<int>(g.dilation);
  const bool unit_stride = sh == 1 && sw == 1;
  auto launch = [&](auto ks, auto step) {
    constexpr int KS = decltype(ks)::value;
    constexpr int ST = decltype(step)::value;
    DepthwiseInputGradKernel<KS, ST><<<grid, kDepthwiseThreads, 0, stream>>>(
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), static_cast<int>(g.h),
        static_cast<int>(g.w), static_cast<int>(g.oh), static_cast<int>(g.ow),
        static_cast<int>(g.c), R, S, sh, sw, ph, pw, dh, dw);
  };
  auto pick = [&](auto ks) {
    constexpr int KS = decltype(ks)::value;
    if (unit_stride)
      launch(std::integral_constant<int, KS>{},
             std::integral_constant<int, 1>{});
    else
      launch(std::integral_constant<int, KS>{},
             std::integral_constant<int, 0>{});
  };
  if (R == 7 && S == 7 && unit_stride)
    pick(std::integral_constant<int, 7>{});
  else if (R == 3 && S == 3 && unit_stride)
    pick(std::integral_constant<int, 3>{});
  else if (sh == 2 && R == 3 && S == 3)
    launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
  else if (unit_stride)
    pick(std::integral_constant<int, 0>{});
  else
    launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  return grad_input;
}

std::shared_ptr<Tensor> DepthwiseBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, const ConvGeom &g,
    cudaStream_t stream) {
  auto grad_weight = std::make_shared<Tensor>(
      std::vector<int64_t>{g.k, g.c / g.groups, g.r, g.s}, DataType::kFLOAT32,
      input->GetDevice());
  const int threads = static_cast<int>(
      std::min<int64_t>(static_cast<int64_t>(g.n) * kDepthwiseWarpSize, 256));
  const bool use_multi_tap =
      g.r == 3 && g.s == 3 && g.dilation == 1 && g.ow <= kDepthwiseWarpSize &&
      (g.ow & (g.ow - 1)) == 0 && (threads & (kDepthwiseWarpSize - 1)) == 0;
  if (use_multi_tap) {
    const int channels = static_cast<int>(g.k);
    const int tpb = channels >= 256 ? 9 : (channels >= 64 ? 3 : 1);
    const int groups = 9 / tpb;
    const int blocks = channels * groups;
    const auto launch = [&](auto tpb_ic) {
      constexpr int TPB = decltype(tpb_ic)::value;
      DepthwiseWeightGrad3x3MultiTapKernel<TPB><<<blocks, threads, 0, stream>>>(
          static_cast<const float *>(grad_output->DataPtr()),
          static_cast<const float *>(input->DataPtr()),
          static_cast<float *>(grad_weight->DataPtr()), static_cast<int>(g.n),
          static_cast<int>(g.h), static_cast<int>(g.w), static_cast<int>(g.oh),
          static_cast<int>(g.ow), channels, static_cast<int>(g.stride),
          static_cast<int>(g.stride), static_cast<int>(g.padding),
          static_cast<int>(g.padding));
    };
    if (tpb == 9) {
      launch(std::integral_constant<int, 9>{});
    } else if (tpb == 3) {
      launch(std::integral_constant<int, 3>{});
    } else {
      launch(std::integral_constant<int, 1>{});
    }
    return grad_weight;
  }
  const int blocks = static_cast<int>(g.k * g.r * g.s);
  DepthwiseWeightGradKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(grad_weight->DataPtr()), static_cast<int>(g.n),
      static_cast<int>(g.h), static_cast<int>(g.w), static_cast<int>(g.oh),
      static_cast<int>(g.ow), static_cast<int>(g.c), static_cast<int>(g.r),
      static_cast<int>(g.s), static_cast<int>(g.stride),
      static_cast<int>(g.stride), static_cast<int>(g.padding),
      static_cast<int>(g.padding), static_cast<int>(g.dilation),
      static_cast<int>(g.dilation));
  return grad_weight;
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride, int64_t padding,
                                      int64_t dilation, int64_t groups) {
  const DataType dtype = input->Dtype();
  CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kFLOAT16 ||
        dtype == DataType::kBFLOAT16)
      << "Conv2d supports FP32, FP16, and BF16";
  CHECK(weight->Dtype() == dtype) << "Conv2d input/weight dtype mismatch";
  // Keep the existing optimized FP32 depthwise kernels and bias path. The
  // autocast boundary returns the result to the requested low-precision dtype.
  if (dtype != DataType::kFLOAT32 && (groups != 1 || bias)) {
    auto fp32_input = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    auto fp32_weight = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
    auto fp32_bias =
        bias ? std::make_shared<Tensor>(bias->To(DataType::kFLOAT32)) : nullptr;
    auto fp32_output = Conv2dForward(fp32_input, fp32_weight, fp32_bias, stride,
                                     padding, dilation, groups);
    return std::make_shared<Tensor>(fp32_output->To(dtype));
  }
  const auto g = MakeGeom(input->Dims(), weight->Dims(), stride, padding,
                          dilation, groups);
  const auto stream = CurrentStream(input->GetDevice());
  std::shared_ptr<Tensor> output;
  if (groups == 1) {
    output = std::make_shared<Tensor>(
        std::vector<int64_t>{g.n, g.k, g.oh, g.ow}, dtype, input->GetDevice());
#ifdef USE_CUDNN
    // Route every dense forward convolution through cuDNN so the execution
    // plan and rounding match the PyTorch CUDA reference, including 1x1
    // pointwise convolutions.
    CudnnConv(ConvKind::kForward, g, input->GetDevice(), input->DataPtr(),
              weight->DataPtr(), output->DataPtr(), dtype);
#else
    GemmConvForward(input, weight, output, g, stream);
#endif
  } else if (groups == g.c && weight->Dims()[1] == 1) {
    output = DepthwiseForward(input, weight, bias, g, stream);
  } else {
    LOG(FATAL) << "CUDA Conv2d supports only groups=1 or depthwise (groups="
               << "in_channels); got groups=" << groups;
  }
  if (bias && groups == 1) {
    AddBias(output, bias, g, stream);
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups) {
  const DataType dtype = weight->Dtype();
  CHECK(grad_output->Dtype() == dtype)
      << "Conv2d grad_output/weight dtype mismatch";
  if (dtype != DataType::kFLOAT32 && groups != 1) {
    auto fp32_weight = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
    auto fp32_grad =
        std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
    auto fp32_result = Conv2dBackwardInput(fp32_weight, fp32_grad, input_dims,
                                           stride, padding, dilation, groups);
    return std::make_shared<Tensor>(fp32_result->To(dtype));
  }
  const auto g =
      MakeGeom(input_dims, weight->Dims(), stride, padding, dilation, groups);
  const auto stream = CurrentStream(grad_output->GetDevice());
  if (groups == 1) {
    auto grad_input =
        std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());
#ifdef USE_CUDNN
    CudnnConv(ConvKind::kBackwardData, g, grad_output->GetDevice(),
              grad_output->DataPtr(), weight->DataPtr(), grad_input->DataPtr(),
              dtype);
#else
    GemmConvBackwardInput(weight, grad_output, grad_input, g, stream);
#endif
    return grad_input;
  }
  CHECK_EQ(groups, g.c) << "CUDA Conv2d supports only groups=1 or depthwise";
  return DepthwiseBackwardInput(weight, grad_output, input_dims, g, stream);
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups) {
  const DataType dtype = input->Dtype();
  CHECK(grad_output->Dtype() == dtype)
      << "Conv2d input/grad_output dtype mismatch";
  if (dtype != DataType::kFLOAT32 && groups != 1) {
    auto fp32_input = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
    auto fp32_grad =
        std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
    auto fp32_result = Conv2dBackwardWeight(fp32_input, fp32_grad, weight_dims,
                                            stride, padding, dilation, groups);
    return std::make_shared<Tensor>(fp32_result->To(dtype));
  }
  const auto g =
      MakeGeom(input->Dims(), weight_dims, stride, padding, dilation, groups);
  const auto stream = CurrentStream(input->GetDevice());
  if (groups == 1) {
    auto grad_weight = std::make_shared<Tensor>(
        std::vector<int64_t>{g.k, g.c, g.r, g.s}, dtype, input->GetDevice());
#ifdef USE_CUDNN
    CudnnConv(ConvKind::kBackwardFilter, g, input->GetDevice(),
              input->DataPtr(), grad_output->DataPtr(), grad_weight->DataPtr(),
              dtype);
#else
    GemmConvBackwardWeight(input, grad_output, grad_weight, g, stream);
#endif
    return grad_weight;
  }
  CHECK_EQ(groups, g.c) << "CUDA Conv2d supports only groups=1 or depthwise";
  return DepthwiseBackwardWeight(input, grad_output, g, stream);
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  if (grad_output->Dtype() != DataType::kFLOAT32) {
    auto fp32_grad =
        std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
    auto fp32_result = Conv2dBackwardBias(fp32_grad);
    return std::make_shared<Tensor>(fp32_result->To(grad_output->Dtype()));
  }
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{dims[1]},
                               DataType::kFLOAT32, grad_output->GetDevice());
  const auto stream = CurrentStream(grad_output->GetDevice());
  BiasGradKernel<<<dims[1], 256, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(grad_bias->DataPtr()), static_cast<int>(dims[1]),
      static_cast<int>(dims[2] * dims[3]), static_cast<int>(dims[0]));
  return grad_bias;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV_KERNEL(Conv2dForward);
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardInput);
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardWeight);
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardBias);

#undef REGISTER_CUDA_CONV_KERNEL
