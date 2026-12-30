#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

template <typename T, int N>
struct __align__(sizeof(T) * N) AccumAlignedVec {
  T val[N];
};

template <typename T, int VecSize>
__global__ void AccumulateGradVecKernel(const T *__restrict__ grad_ptr, T rate,
                                        T *__restrict__ tensor_ptr,
                                        size_t num_elements) {
  using VecT = AccumAlignedVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    const VecT g = *reinterpret_cast<const VecT *>(grad_ptr + base);
    VecT t = *reinterpret_cast<const VecT *>(tensor_ptr + base);
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      t.val[i] += common::cuda::Mul(g.val[i], rate);
    }
    *reinterpret_cast<VecT *>(tensor_ptr + base) = t;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate);
  }
}

}  // namespace

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  constexpr size_t kThreadsPerBlock = 256;
  constexpr size_t kMaxGrid = 65535;

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        const auto *grad_ptr = static_cast<const T *>(gradient->DataPtr());
        auto *tensor_ptr = static_cast<T *>(tensor->DataPtr());
        constexpr int kVec = (sizeof(T) <= 16) ? (16 / sizeof(T)) : 1;
        if constexpr (kVec > 1) {
          if (num_elements >= static_cast<size_t>(kVec) &&
              reinterpret_cast<uintptr_t>(grad_ptr) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(tensor_ptr) % 16 == 0) {
            const size_t num_vecs = num_elements / kVec;
            const size_t grid =
                std::min(CEIL_DIV(num_vecs, kThreadsPerBlock), kMaxGrid);
            AccumulateGradVecKernel<T, kVec>
                <<<grid, kThreadsPerBlock, 0, cuda_stream>>>(
                    grad_ptr, common::cuda::Cast<T>(rate), tensor_ptr,
                    num_elements);
            return;
          }
        }
        const int num_blocks = static_cast<int>(
            (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
        AccumulateGradKernel<<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
            grad_ptr, rate, tensor_ptr, num_elements);
      },
      "CUDA AccumulateGrad");
}

namespace {

struct AdamOptions {
  float learning_rate;
  float beta1;
  float beta2;
  float eps;
  float bias_correction_m;
  float bias_correction_v;
};

AdamOptions MakeAdamOptions(float lr, float beta1, float beta2, float eps,
                            int64_t t) {
  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);
  return {lr, beta1, beta2, eps, bias_correction_m, bias_correction_v};
}

// Keep the same rounding, including the two FP32 bias-correction divisions,
// in the scalar and batched paths.
template <typename T>
__device__ __forceinline__ void AdamUpdate(const T &grad, T &param, T &m, T &v,
                                           AdamOptions opt) {
  m = common::cuda::Fma(common::cuda::Cast<T>(opt.beta1), m,
                        common::cuda::Cast<T>(1 - opt.beta1) * grad);
  v = common::cuda::Fma(common::cuda::Cast<T>(opt.beta2), v,
                        common::cuda::Cast<T>(1 - opt.beta2) * grad * grad);
  const float m_hat = common::cuda::Cast<float>(m) / opt.bias_correction_m;
  const float v_hat = common::cuda::Cast<float>(v) / opt.bias_correction_v;
  param = common::cuda::Sub(
      param, common::cuda::Cast<T>(opt.learning_rate * m_hat *
                                   __frcp_rn(__fsqrt_rn(v_hat) + opt.eps)));
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T *grad, T *param, size_t n,
                                         T *m, T *v, AdamOptions opt) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    AdamUpdate(grad[idx], param[idx], m[idx], v[idx], opt);
  }
}

struct AdamPointers {
  const float *grad;
  float *param;
  float *m;
  float *v;
};

// Pass the descriptor table by value, below CUDA's 4 KiB kernel argument
// limit. The batch needs no device allocation and no descriptor-copy kernel.
constexpr size_t kAdamBatchSize = 64;
struct AdamBatch {
  AdamPointers tensors[kAdamBatchSize];
};

__global__ void AdamBatchKernel(AdamBatch batch, size_t n, AdamOptions opt) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const AdamPointers p = batch.tensors[blockIdx.y];
  const float grad = p.grad[idx];
  float param = p.param[idx];
  float m = p.m[idx];
  float v = p.v[idx];
  AdamUpdate(grad, param, m, v, opt);
  p.m[idx] = m;
  p.v[idx] = v;
  p.param[idx] = param;
}

}  // namespace

bool TryAdamBatch(const std::vector<std::shared_ptr<Tensor>> &params,
                  const std::vector<std::shared_ptr<Tensor>> &first,
                  const std::vector<std::shared_ptr<Tensor>> &second, float lr,
                  float beta1, float beta2, float eps, int64_t t) {
  if (params.empty() || first.size() != params.size() ||
      second.size() != params.size()) {
    return false;
  }
  const auto device = params.front()->GetDevice();
  constexpr size_t kThreads = 256;
  struct Item {
    size_t n;
    AdamPointers ptrs;
  };
  std::vector<Item> items;
  std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
  items.reserve(params.size());
  ranges.reserve(params.size() * 4);
  for (size_t i = 0; i < params.size(); ++i) {
    const auto &param = params[i];
    const auto grad = param->grad();
    if (!grad || !grad->NumElements()) {
      continue;
    }
    const auto n = grad->NumElements();
    if ((n - 1) / kThreads >= std::numeric_limits<int>::max()) {
      return false;
    }
    for (const auto *x :
         {grad.get(), param.get(), first[i].get(), second[i].get()}) {
      if (x->GetDevice() != device || x->Dtype() != DataType::kFLOAT32 ||
          x->NumElements() != n || !x->IsContiguous()) {
        return false;
      }
      const auto addr = reinterpret_cast<uintptr_t>(x->DataPtr());
      ranges.emplace_back(addr, addr + n * sizeof(float));
    }
    items.push_back({n,
                     {static_cast<const float *>(grad->DataPtr()),
                      static_cast<float *>(param->DataPtr()),
                      static_cast<float *>(first[i]->DataPtr()),
                      static_cast<float *>(second[i]->DataPtr())}});
  }

  // Shared or overlapping views, including writes to another parameter's
  // gradient, must retain the scalar dispatch order. Validate before launching.
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) {
      return false;
    }
  }
  std::sort(items.begin(), items.end(),
            [](const Item &a, const Item &b) { return a.n < b.n; });
  const auto opt = MakeAdamOptions(lr, beta1, beta2, eps, t);
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  AdamBatch batch{};
  for (size_t pos = 0; pos < items.size();) {
    const size_t n = items[pos].n;
    unsigned count = 0;
    while (pos < items.size() && items[pos].n == n && count < kAdamBatchSize) {
      batch.tensors[count++] = items[pos++].ptrs;
    }
    const auto blocks = static_cast<unsigned>(1 + (n - 1) / kThreads);
    AdamBatchKernel<<<dim3(blocks, count), kThreads, 0, stream>>>(batch, n,
                                                                  opt);
  }
  return true;
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const size_t num_elements = grad->NumElements();
  if (!num_elements) {
    return;
  }
  const auto opt = MakeAdamOptions(learning_rate, beta1, beta2, eps, t);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            opt);
      },
      "CUDA AdamAccumulateGrad");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(TryAdamBatch)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
