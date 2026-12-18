#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;

// Cap slots so MultiTensorSGDMeta + scalar kernel args stay safely under
// CUDA's 4096-byte kernel parameter limit while keeping size_t num_elements.
constexpr int kMaxMultiTensorSGD = 108;
constexpr int kSGDMaskWords = (kMaxMultiTensorSGD + 63) / 64;
constexpr int kMultiTensorSGDBlockSize = 256;
constexpr size_t kMultiTensorSGDChunkElems = 16384;
constexpr size_t kMaxBlocksPerMultiTensor = 1024;

template <typename T>
struct MultiTensorSGDMeta {
  int num_tensors;
  uint64_t aligned_mask[kSGDMaskWords];
  const T *grads[kMaxMultiTensorSGD];
  T *params[kMaxMultiTensorSGD];
  T *velocities[kMaxMultiTensorSGD];
  size_t num_elements[kMaxMultiTensorSGD];
  uint32_t block_offsets[kMaxMultiTensorSGD + 1];
};
static_assert(sizeof(MultiTensorSGDMeta<float>) <= 4000);
static_assert(kMaxMultiTensorSGD <= kSGDMaskWords * 64);

template <typename ComputeT>
__device__ __forceinline__ ComputeT ExactFma(ComputeT a, ComputeT b,
                                             ComputeT c) {
  if constexpr (std::is_same_v<ComputeT, double>) {
    return __fma_rn(a, b, c);
  } else {
    return __fmaf_rn(a, b, c);
  }
}

template <typename ComputeT>
__device__ __forceinline__ ComputeT ExactMul(ComputeT a, ComputeT b) {
  if constexpr (std::is_same_v<ComputeT, double>) {
    return __dmul_rn(a, b);
  } else {
    return __fmul_rn(a, b);
  }
}

template <typename T>
__device__ __forceinline__ void SGDUpdateElement(
    T g_in, T *p_inout, T *v_inout, float learning_rate, float momentum,
    float weight_decay, float dampening, bool nesterov, bool first_step) {
  using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;
  ComputeT d_p = common::cuda::Cast<ComputeT>(g_in);
  const ComputeT p = common::cuda::Cast<ComputeT>(*p_inout);
  const ComputeT lr = static_cast<ComputeT>(learning_rate);
  const ComputeT mu = static_cast<ComputeT>(momentum);
  const ComputeT wd = static_cast<ComputeT>(weight_decay);
  const ComputeT damp = static_cast<ComputeT>(1.0f - dampening);
  if (wd != ComputeT(0)) {
    d_p = ExactFma(wd, p, d_p);
  }
  if (mu != ComputeT(0)) {
    ComputeT v;
    if (first_step) {
      v = d_p;
    } else {
      // Explicit FMA order ensures scalar and vectorized paths are bitwise
      // identical regardless of pointer alignment.
      v = ExactFma(mu, common::cuda::Cast<ComputeT>(*v_inout),
                   ExactMul(damp, d_p));
    }
    *v_inout = common::cuda::Cast<T>(v);
    d_p = nesterov ? ExactFma(mu, v, d_p) : v;
  }
  *p_inout = common::cuda::Cast<T>(ExactFma(-lr, d_p, p));
}

template <typename T>
__device__ __forceinline__ void SGDUpdateScalarAt(
    const T *__restrict__ grad_data, T *__restrict__ param_data,
    T *__restrict__ v_data, size_t idx, float learning_rate, float momentum,
    float weight_decay, float dampening, bool nesterov, bool first_step) {
  T p = param_data[idx];
  T v = (v_data != nullptr && !first_step) ? v_data[idx]
                                           : common::cuda::Cast<T>(0.0f);
  SGDUpdateElement(grad_data[idx], &p, &v, learning_rate, momentum,
                   weight_decay, dampening, nesterov, first_step);
  param_data[idx] = p;
  if (v_data != nullptr) {
    v_data[idx] = v;
  }
}

template <typename T, int VecSize>
__device__ __forceinline__ void SGDUpdateVectorAt(
    const AlignedVector<T, VecSize> *__restrict__ g_vecs,
    AlignedVector<T, VecSize> *__restrict__ p_vecs,
    AlignedVector<T, VecSize> *__restrict__ v_vecs, size_t vid,
    float learning_rate, float momentum, float weight_decay, float dampening,
    bool nesterov, bool first_step) {
  using VecT = AlignedVector<T, VecSize>;
  const VecT g_vec = g_vecs[vid];
  VecT p_vec = p_vecs[vid];
  VecT v_vec;
  if (v_vecs != nullptr && !first_step) {
    v_vec = v_vecs[vid];
  }
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    SGDUpdateElement(g_vec.val[i], &p_vec.val[i], &v_vec.val[i], learning_rate,
                     momentum, weight_decay, dampening, nesterov, first_step);
  }
  p_vecs[vid] = p_vec;
  if (v_vecs != nullptr) {
    v_vecs[vid] = v_vec;
  }
}

template <typename T, int VecSize>
__global__ void SGDAccumulateGradMultiTensorKernel(
    MultiTensorSGDMeta<T> meta, float learning_rate, float momentum,
    float weight_decay, float dampening, bool nesterov, bool first_step) {
  const uint32_t bid = blockIdx.x;
  int lo = 0;
  int hi = meta.num_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (meta.block_offsets[mid] <= bid) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }

  const int t_idx = lo;
  const uint32_t local_block = bid - meta.block_offsets[t_idx];
  const uint32_t tensor_blocks =
      meta.block_offsets[t_idx + 1] - meta.block_offsets[t_idx];
  const size_t stride =
      static_cast<size_t>(tensor_blocks) * kMultiTensorSGDBlockSize;

  const T *__restrict__ grad_data = meta.grads[t_idx];
  T *__restrict__ param_data = meta.params[t_idx];
  T *__restrict__ v_data = meta.velocities[t_idx];
  const size_t num_elements = meta.num_elements[t_idx];
  const size_t tid_base =
      static_cast<size_t>(local_block) * kMultiTensorSGDBlockSize + threadIdx.x;

  if (((meta.aligned_mask[t_idx >> 6] >> (t_idx & 63)) & 1ULL) != 0ULL) {
    using VecT = AlignedVector<T, VecSize>;
    const auto *g_vecs = reinterpret_cast<const VecT *>(grad_data);
    auto *p_vecs = reinterpret_cast<VecT *>(param_data);
    auto *v_vecs = reinterpret_cast<VecT *>(v_data);
    const size_t num_vecs = num_elements / VecSize;

    for (size_t vid = tid_base; vid < num_vecs; vid += stride) {
      SGDUpdateVectorAt<T, VecSize>(g_vecs, p_vecs, v_vecs, vid, learning_rate,
                                    momentum, weight_decay, dampening, nesterov,
                                    first_step);
    }

    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid_base; idx < num_elements;
         idx += stride) {
      SGDUpdateScalarAt(grad_data, param_data, v_data, idx, learning_rate,
                        momentum, weight_decay, dampening, nesterov,
                        first_step);
    }
  } else {
    for (size_t idx = tid_base; idx < num_elements; idx += stride) {
      SGDUpdateScalarAt(grad_data, param_data, v_data, idx, learning_rate,
                        momentum, weight_decay, dampening, nesterov,
                        first_step);
    }
  }
}

template <typename T>
__global__ void AccumulateGradScalarKernel(const T *grad_ptr, float rate,
                                           T *tensor_ptr, size_t num_elements) {
  const T rate_t = common::cuda::Cast<T>(rate);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_t);
  }
}

template <typename T, int VecSize>
__global__ void AccumulateGradVectorizedKernel(const T *grad_ptr, float rate,
                                               T *tensor_ptr,
                                               size_t num_elements) {
  using VecT = AlignedVector<T, VecSize>;
  const T rate_t = common::cuda::Cast<T>(rate);
  const auto *g_vecs = reinterpret_cast<const VecT *>(grad_ptr);
  auto *t_vecs = reinterpret_cast<VecT *>(tensor_ptr);

  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const VecT g_vec = g_vecs[vid];
    VecT t_vec = t_vecs[vid];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      t_vec.val[i] += common::cuda::Mul(g_vec.val[i], rate_t);
    }
    t_vecs[vid] = t_vec;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_t);
  }
}

}  // namespace

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  const auto cuda_stream = core::cuda::GetCudaStream(tensor->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [&]<typename T>() {
        const auto *g_ptr = static_cast<const T *>(gradient->DataPtr());
        auto *t_ptr = static_cast<T *>(tensor->DataPtr());
        constexpr int VecSize = kVecSize<T>;
        if (num_elements >= static_cast<size_t>(VecSize) &&
            IsAligned16(g_ptr) && IsAligned16(t_ptr)) {
          const size_t num_vecs = num_elements / VecSize;
          const dim3 block(ChooseBlockSize(num_vecs));
          const dim3 grid(ComputeGrid1D(num_vecs, block.x));
          AccumulateGradVectorizedKernel<T, VecSize>
              <<<grid, block, 0, cuda_stream>>>(g_ptr, rate, t_ptr,
                                                num_elements);
        } else {
          const dim3 block(ChooseBlockSize(num_elements));
          const dim3 grid(ComputeGrid1D(num_elements, block.x));
          AccumulateGradScalarKernel<T><<<grid, block, 0, cuda_stream>>>(
              g_ptr, rate, t_ptr, num_elements);
        }
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AccumulateGrad");
}

void SGDAccumulateGradMultiTensor(
    const std::vector<std::shared_ptr<Tensor>> &grads,
    const std::vector<std::shared_ptr<Tensor>> &params,
    const std::vector<std::shared_ptr<Tensor>> &momentum_buffers,
    float learning_rate, float momentum, float weight_decay, float dampening,
    bool nesterov, int64_t t) {
  CHECK_EQ(grads.size(), params.size());
  if (momentum != 0.0f) {
    CHECK_EQ(momentum_buffers.size(), params.size());
  }
  if (params.empty()) {
    return;
  }

  CHECK(params[0] != nullptr);
  const Device device = params[0]->GetDevice();
  const DataType dtype = params[0]->Dtype();
  const auto cuda_stream = core::cuda::GetCudaStream(device);
  const bool first_step = (t == 1);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        constexpr int VecSize = kVecSize<T>;
        MultiTensorSGDMeta<T> meta{};
        auto reset_meta = [&]() {
          meta.num_tensors = 0;
          std::fill_n(meta.aligned_mask, kSGDMaskWords, 0ULL);
          meta.block_offsets[0] = 0u;
        };
        auto launch_batch = [&]() {
          if (meta.num_tensors == 0) {
            return;
          }
          const uint32_t total_blocks = meta.block_offsets[meta.num_tensors];
          SGDAccumulateGradMultiTensorKernel<T, VecSize>
              <<<total_blocks, kMultiTensorSGDBlockSize, 0, cuda_stream>>>(
                  meta, learning_rate, momentum, weight_decay, dampening,
                  nesterov, first_step);
          CUDA_CHECK(cudaGetLastError());
          reset_meta();
        };

        reset_meta();

        for (size_t i = 0; i < params.size(); ++i) {
          const auto &grad = grads[i];
          const auto &param = params[i];
          CHECK(grad != nullptr && param != nullptr);
          CHECK(param->GetDevice() == device && grad->GetDevice() == device);
          CHECK(param->Dtype() == dtype && grad->Dtype() == dtype);
          CHECK_EQ(grad->NumElements(), param->NumElements());

          T *v_typed = nullptr;
          if (momentum != 0.0f) {
            const auto &vel = momentum_buffers[i];
            CHECK(vel != nullptr);
            CHECK(vel->GetDevice() == device && vel->Dtype() == dtype);
            CHECK_EQ(vel->NumElements(), param->NumElements());
            v_typed = static_cast<T *>(vel->DataPtr());
          }

          const size_t numel = param->NumElements();
          if (numel == 0) {
            continue;
          }

          const auto *g_typed = static_cast<const T *>(grad->DataPtr());
          auto *p_typed = static_cast<T *>(param->DataPtr());
          const bool aligned = (numel >= static_cast<size_t>(VecSize)) &&
                               IsAligned16(g_typed) && IsAligned16(p_typed) &&
                               (v_typed == nullptr || IsAligned16(v_typed));

          const size_t blocks =
              std::clamp<size_t>((numel + kMultiTensorSGDChunkElems - 1) /
                                     kMultiTensorSGDChunkElems,
                                 size_t{1}, kMaxBlocksPerMultiTensor);
          const int slot = meta.num_tensors;
          meta.grads[slot] = g_typed;
          meta.params[slot] = p_typed;
          meta.velocities[slot] = v_typed;
          meta.num_elements[slot] = numel;
          if (aligned) {
            meta.aligned_mask[slot >> 6] |= (uint64_t{1} << (slot & 63));
          }
          meta.block_offsets[slot + 1] =
              meta.block_offsets[slot] + static_cast<uint32_t>(blocks);
          meta.num_tensors = slot + 1;

          if (meta.num_tensors == kMaxMultiTensorSGD) {
            launch_batch();
          }
        }
        launch_batch();
      },
      "CUDA SGDAccumulateGradMultiTensor");
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &momentum_buffer,
                       float learning_rate, float momentum, float weight_decay,
                       float dampening, bool nesterov, int64_t t) {
  std::vector<std::shared_ptr<Tensor>> momentum_buffers;
  if (momentum != 0.0f) {
    momentum_buffers.push_back(momentum_buffer);
  }
  SGDAccumulateGradMultiTensor({grad}, {param}, momentum_buffers, learning_rate,
                               momentum, weight_decay, dampening, nesterov, t);
}

template <typename T>
__global__ void AdamAccumulateGradKernel(
    const T *__restrict__ grad_data, T *__restrict__ param_data,
    size_t num_elements, T *__restrict__ m_data, T *__restrict__ v_data,
    float learning_rate, float beta1, float beta2, float eps,
    const float bias_correction_m, const float bias_correction_v) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    m_data[idx] =
        common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                          common::cuda::Cast<T>(1 - beta1) * grad_data[idx]);
    v_data[idx] = common::cuda::Fma(
        common::cuda::Cast<T>(beta2), v_data[idx],
        common::cuda::Cast<T>(1 - beta2) * grad_data[idx] * grad_data[idx]);

    const float m_hat =
        common::cuda::Cast<float>(m_data[idx]) / bias_correction_m;
    const float v_hat =
        common::cuda::Cast<float>(v_data[idx]) / bias_correction_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>(learning_rate * m_hat *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  const dim3 block(ChooseBlockSize(num_elements));
  const dim3 grid(ComputeGrid1D(num_elements, block.x));
  const auto cuda_stream = core::cuda::GetCudaStream(grad->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [&]<typename T>() {
        AdamAccumulateGradKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AdamAccumulateGrad");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradMultiTensor)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
