#include "infini_train/src/core/runtime/cuda/vision_cudnn.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include <cudnn.h>
#include <cudnn_frontend.h>

namespace infini_train::core::cuda {
namespace {
namespace fe = cudnn_frontend;

void CheckCudnn(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(status));
  }
}

using ConvKey = std::array<int64_t, 14>;
using BatchNormKey = std::array<int64_t, 4>;

struct Descriptor {
  cudnnTensorDescriptor_t value = nullptr;
  Descriptor() { CheckCudnn(cudnnCreateTensorDescriptor(&value)); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  ~Descriptor() {
    if (value != nullptr) {
      cudnnDestroyTensorDescriptor(value);
    }
  }
};

struct BatchNormDescriptors {
  Descriptor data, stats;
  explicit BatchNormDescriptors(const Tensor &input) {
    const auto &d = input.Dims();
    CheckCudnn(cudnnSetTensor4dDescriptor(data.value, CUDNN_TENSOR_NCHW,
                                          CUDNN_DATA_FLOAT, d[0], d[1], d[2],
                                          d[3]));
    CheckCudnn(cudnnDeriveBNTensorDescriptor(stats.value, data.value,
                                             CUDNN_BATCHNORM_SPATIAL));
  }
};

struct Context {
  static constexpr size_t kMaxCachedWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;

  cudnnHandle_t handle = nullptr;
  cudaStream_t last_stream = nullptr;
  std::map<ConvKey, std::optional<fe::ExecutionPlan>> plans;
  std::map<BatchNormKey, std::unique_ptr<BatchNormDescriptors>> bn_descs;
  void *workspace = nullptr;
  size_t workspace_bytes = 0;

  Context() { CheckCudnn(cudnnCreate(&handle)); }
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;
  ~Context() {
    if (workspace != nullptr) {
      (void)cudaFree(workspace);
      workspace = nullptr;
      workspace_bytes = 0;
    }
    bn_descs.clear();
    plans.clear();
    if (handle != nullptr) {
      cudnnDestroy(handle);
    }
  }

  void *EnsureWorkspace(size_t bytes, cudaStream_t stream) {
    if (bytes == 0 || bytes > kMaxCachedWorkspaceBytes) {
      return nullptr;
    }
    if (workspace != nullptr && last_stream != nullptr &&
        last_stream != stream) {
      CUDA_CHECK(cudaStreamSynchronize(last_stream));
    }
    if (bytes > workspace_bytes) {
      if (workspace != nullptr) {
        CUDA_CHECK(cudaFree(workspace));
        workspace = nullptr;
        workspace_bytes = 0;
      }
      CUDA_CHECK(cudaMalloc(&workspace, bytes));
      workspace_bytes = bytes;
    }
    last_stream = stream;
    return workspace;
  }

  const BatchNormDescriptors &GetBatchNormDescriptors(const Tensor &input) {
    const auto &d = input.Dims();
    const BatchNormKey key{d[0], d[1], d[2], d[3]};
    auto it = bn_descs.find(key);
    if (it == bn_descs.end()) {
      if (bn_descs.size() >= 128) {
        bn_descs.clear();
      }
      it = bn_descs.emplace(key, std::make_unique<BatchNormDescriptors>(input))
               .first;
    }
    return *it->second;
  }
};

Context &GetContext(Device device, cudaStream_t stream) {
  thread_local std::map<int, Context> contexts;
  auto &ctx = contexts[device.index()];
  CheckCudnn(cudnnSetStream(ctx.handle, stream));
  return ctx;
}

fe::Tensor Describe(int64_t id, const Tensor &tensor) {
  const auto &d = tensor.Dims();
  const int64_t strides[] = {d[1] * d[2] * d[3], d[2] * d[3], d[3], 1};
  return fe::TensorBuilder()
      .setDataType(CUDNN_DATA_FLOAT)
      .setDim(4, d.data())
      .setStride(4, strides)
      .setId(id)
      .setAlignment(16)
      .build();
}

std::optional<fe::ExecutionPlan> MakePlan(
    ConvPass pass, cudnnHandle_t handle, const Tensor &input,
    const Tensor &weight, const Tensor &output, const int64_t *stride,
    const int64_t *pad, bool deterministic) {
  auto x = Describe('x', input);
  auto w = Describe('w', weight);
  auto y = Describe('y', output);
  const int64_t dilation[] = {1, 1};
  auto conv = fe::ConvDescBuilder()
                  .setComputeType(CUDNN_DATA_FLOAT)
                  .setMathMode(CUDNN_CROSS_CORRELATION)
                  .setSpatialDimCount(2)
                  .setPrePadding(2, pad)
                  .setPostPadding(2, pad)
                  .setDilation(2, dilation)
                  .setSpatialStride(2, stride)
                  .build();
  auto type = CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR;
  if (pass == ConvPass::kInputGrad) {
    type = CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR;
  } else if (pass == ConvPass::kWeightGrad) {
    type = CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR;
  }
  fe::OperationBuilder builder(type);
  if (pass == ConvPass::kInputGrad) {
    builder.setdxDesc(x).setwDesc(w).setdyDesc(y);
  } else if (pass == ConvPass::kWeightGrad) {
    builder.setxDesc(x).setdwDesc(w).setdyDesc(y);
  } else {
    builder.setxDesc(x).setwDesc(w).setyDesc(y);
  }
  auto op = builder.setcDesc(conv).setAlpha(1.0f).setBeta(0.0f).build();
  const fe::Operation *ops[] = {&op};
  auto graph = fe::OperationGraphBuilder()
                   .setHandle(handle)
                   .setOperationGraph(1, ops)
                   .build();
  auto heur = fe::EngineHeuristicsBuilder()
                  .setOperationGraph(graph)
                  .setHeurMode(CUDNN_HEUR_MODE_INSTANT)
                  .build();
  for (auto &cfg : heur.getEngineConfig(heur.getEngineConfigCount())) {
    auto desc = cfg->get_backend_descriptor();
    if ((deterministic &&
         fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC>(desc)) ||
        fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS>(desc) ||
        fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_TENSOR_CORE>(desc)) {
      continue;
    }
    try {
      auto plan = fe::ExecutionPlanBuilder()
                      .setHandle(handle)
                      .setEngineConfig(cfg, graph.getTag())
                      .build();
      // FFT input gradients can require more than 1.5 GiB even on 4x4
      // maps. Keep looking for a smaller plan in that case.
      constexpr int64_t kInputGradWorkspaceLimit = 512LL * 1024 * 1024;
      if (pass == ConvPass::kInputGrad &&
          plan.getWorkspaceSize() > kInputGradWorkspaceLimit) {
        continue;
      }
      return plan;
    } catch (fe::cudnnException &e) {
      if (e.getCudnnStatus() != CUDNN_STATUS_NOT_SUPPORTED) {
        throw;
      }
      VLOG(1) << "Unsupported cuDNN plan: " << e.what();
    }
  }
  return std::nullopt;
}
}  // namespace

bool TryCudnnConv(ConvPass pass, cudaStream_t stream, Tensor &input,
                  Tensor &weight, Tensor &output, int64_t stride_h,
                  int64_t stride_w, int64_t pad_h, int64_t pad_w,
                  bool deterministic) {
  for (auto *tensor : {&input, &weight, &output}) {
    if (tensor->Dtype() != DataType::kFLOAT32 ||
        reinterpret_cast<uintptr_t>(tensor->DataPtr()) % 16 != 0) {
      return false;
    }
  }
  DeviceGuard guard(input.GetDevice());
  auto &ctx = GetContext(input.GetDevice(), stream);
  const auto &x = input.Dims();
  const auto &w = weight.Dims();
  const ConvKey key{x[0],
                    x[1],
                    x[2],
                    x[3],
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    stride_h,
                    stride_w,
                    pad_h,
                    pad_w,
                    static_cast<int64_t>(pass),
                    static_cast<int64_t>(deterministic)};
  auto it = ctx.plans.find(key);
  if (it == ctx.plans.end()) {
    const int64_t stride[] = {stride_h, stride_w};
    const int64_t pad[] = {pad_h, pad_w};
    std::optional<fe::ExecutionPlan> plan;
    try {
      plan = MakePlan(pass, ctx.handle, input, weight, output, stride, pad,
                      deterministic);
    } catch (fe::cudnnException &e) {
      if (e.getCudnnStatus() != CUDNN_STATUS_NOT_SUPPORTED) {
        throw;
      }
    }
    if (!plan) {
      VLOG(1) << "Using native convolution: no FP32 cuDNN plan (deterministic="
              << deterministic << ")";
    }
    if (ctx.plans.size() >= 128) {
      ctx.plans.clear();
    }
    it = ctx.plans.emplace(key, std::move(plan)).first;
  }
  if (!it->second) {
    return false;
  }
  const auto &plan = *it->second;
  const int64_t bytes = plan.getWorkspaceSize();
  std::optional<Tensor> temp_workspace;
  void *workspace_ptr = nullptr;
  if (bytes > 0) {
    workspace_ptr = ctx.EnsureWorkspace(static_cast<size_t>(bytes), stream);
    if (workspace_ptr == nullptr) {
      temp_workspace.emplace(std::vector<int64_t>{bytes}, DataType::kUINT8,
                             input.GetDevice());
      workspace_ptr = temp_workspace->DataPtr();
    }
  }
  int64_t ids[] = {'x', 'w', 'y'};
  void *ptrs[] = {input.DataPtr(), weight.DataPtr(), output.DataPtr()};
  auto pack = fe::VariantPackBuilder()
                  .setWorkspacePointer(workspace_ptr)
                  .setDataPointers(3, ptrs)
                  .setUids(3, ids)
                  .build();
  CheckCudnn(cudnnBackendExecute(ctx.handle, plan.get_raw_desc(),
                                 pack.get_raw_desc()));
  return true;
}

void CudnnBatchNormForward(cudaStream_t stream, Tensor &input, Tensor &weight,
                           Tensor &bias, Tensor &output, Tensor &running_mean,
                           Tensor &running_var, Tensor &mean, Tensor &invstd,
                           float momentum, float eps) {
  DeviceGuard guard(input.GetDevice());
  auto &ctx = GetContext(input.GetDevice(), stream);
  const auto &descs = ctx.GetBatchNormDescriptors(input);
  const float alpha = 1.0f, beta = 0.0f;
  CheckCudnn(cudnnBatchNormalizationForwardTraining(
      ctx.handle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, descs.data.value,
      input.DataPtr(), descs.data.value, output.DataPtr(), descs.stats.value,
      weight.DataPtr(), bias.DataPtr(), momentum, running_mean.DataPtr(),
      running_var.DataPtr(), eps, mean.DataPtr(), invstd.DataPtr()));
}

void CudnnBatchNormBackward(cudaStream_t stream, Tensor &input, Tensor &weight,
                            Tensor &mean, Tensor &invstd, Tensor &dy,
                            Tensor &dx, Tensor &dw, Tensor &db, float eps) {
  DeviceGuard guard(input.GetDevice());
  auto &ctx = GetContext(input.GetDevice(), stream);
  const auto &descs = ctx.GetBatchNormDescriptors(input);
  const float alpha = 1.0f, beta = 0.0f;
  CheckCudnn(cudnnBatchNormalizationBackward(
      ctx.handle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, &alpha, &beta,
      descs.data.value, input.DataPtr(), descs.data.value, dy.DataPtr(),
      descs.data.value, dx.DataPtr(), descs.stats.value, weight.DataPtr(),
      dw.DataPtr(), db.DataPtr(), eps, mean.DataPtr(), invstd.DataPtr()));
}
}  // namespace infini_train::core::cuda
