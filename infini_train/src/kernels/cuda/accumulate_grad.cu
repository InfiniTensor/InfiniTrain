#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kAccumulateThreads = 256;
constexpr size_t kMaxAccumulateBlocks = 262144;
// Keep by-value multi-tensor launch structs well below the 4 KB constant
// parameter buffer limit (SGD: ~1.8 KB, Adam: ~2.1 KB).
constexpr int kMultiTensorSgdChunk = 64;
constexpr int kMultiTensorAdamChunk = 48;
constexpr int kMultiTensorSgdShadowChunk = 56;
constexpr int kMultiTensorAdamShadowChunk = 40;
constexpr size_t kMultiTensorDirectThreshold = 8192;
constexpr size_t kMultiTensorMaxBlocksPerTensor = 4096;

struct AdamBiasParams {
  float step_size;
  float inv_bc_v;
};

inline AdamBiasParams ComputeAdamBiasParams(float learning_rate, float beta1,
                                            float beta2, int64_t t) {
  const double td = static_cast<double>(t);
  const double bc_m = 1.0 - std::pow(static_cast<double>(beta1), td);
  const double bc_v = 1.0 - std::pow(static_cast<double>(beta2), td);
  return {
      static_cast<float>(static_cast<double>(learning_rate) / bc_m),
      static_cast<float>(1.0 / bc_v),
  };
}

template <typename T>
struct MultiTensorSgdChunk {
  const T *grads[kMultiTensorSgdChunk] = {};
  T *params[kMultiTensorSgdChunk] = {};
  size_t numels[kMultiTensorSgdChunk] = {};
  uint32_t prefix_blocks[kMultiTensorSgdChunk + 1] = {};
  int count = 0;
};

template <typename T>
struct MultiTensorAdamChunk {
  const T *grads[kMultiTensorAdamChunk] = {};
  T *params[kMultiTensorAdamChunk] = {};
  T *ms[kMultiTensorAdamChunk] = {};
  T *vs[kMultiTensorAdamChunk] = {};
  size_t numels[kMultiTensorAdamChunk] = {};
  uint32_t prefix_blocks[kMultiTensorAdamChunk + 1] = {};
  int count = 0;
};

template <typename TShadow>
struct MultiTensorSgdShadowChunk {
  const float *grads[kMultiTensorSgdShadowChunk] = {};
  float *params[kMultiTensorSgdShadowChunk] = {};
  TShadow *shadows[kMultiTensorSgdShadowChunk] = {};
  size_t numels[kMultiTensorSgdShadowChunk] = {};
  uint32_t prefix_blocks[kMultiTensorSgdShadowChunk + 1] = {};
  int count = 0;
};

template <typename TShadow>
struct MultiTensorAdamShadowChunk {
  const float *grads[kMultiTensorAdamShadowChunk] = {};
  float *params[kMultiTensorAdamShadowChunk] = {};
  float *ms[kMultiTensorAdamShadowChunk] = {};
  float *vs[kMultiTensorAdamShadowChunk] = {};
  TShadow *shadows[kMultiTensorAdamShadowChunk] = {};
  size_t numels[kMultiTensorAdamShadowChunk] = {};
  uint32_t prefix_blocks[kMultiTensorAdamShadowChunk + 1] = {};
  int count = 0;
};

static_assert(sizeof(MultiTensorSgdShadowChunk<nv_bfloat16>) < 3584,
              "MultiTensorSgdShadowChunk exceeds safe kernel param size");
static_assert(sizeof(MultiTensorAdamShadowChunk<nv_bfloat16>) < 3584,
              "MultiTensorAdamShadowChunk exceeds safe kernel param size");

inline bool IsAligned8(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 8U) == 0U;
}

__device__ __forceinline__ int FindChunkTensor(const uint32_t *prefix_blocks,
                                               int count, uint32_t bid) {
  int lo = 0;
  int hi = count;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (bid < prefix_blocks[mid]) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return lo;
}

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVector {
  T val[N];
};

template <typename T>
constexpr int kAccumulateVecSize = 16 / sizeof(T);

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16U) == 0U;
}

inline int ChooseGridBlocks(size_t work_items) {
  const size_t blocks =
      (work_items + kAccumulateThreads - 1) / kAccumulateThreads;
  return static_cast<int>(std::min(blocks, kMaxAccumulateBlocks));
}

}  // namespace

template <typename T>
__global__ void AccumulateGradKernel(const T *__restrict__ grad_ptr, float rate,
                                     T *__restrict__ tensor_ptr,
                                     size_t num_elements) {
  const T rate_t = common::cuda::Cast<T>(rate);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_t);
  }
}

template <typename T, int VecSize>
__global__ void AccumulateGradKernelVec(const T *__restrict__ grad_ptr,
                                        float rate, T *__restrict__ tensor_ptr,
                                        size_t num_elements) {
  using VecT = AlignedVector<T, VecSize>;
  const T rate_t = common::cuda::Cast<T>(rate);
  const size_t num_vecs = num_elements / VecSize;
  const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_ptr);
  VecT *t_vecs = reinterpret_cast<VecT *>(tensor_ptr);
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

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }
  if (tensor->GetStorage()) {
    tensor->GetStorage()->BumpVersion();
  }

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        constexpr int VecSize = kAccumulateVecSize<T>;
        const T *grad_ptr = static_cast<const T *>(gradient->DataPtr());
        T *tensor_ptr = static_cast<T *>(tensor->DataPtr());
        if (num_elements >= static_cast<size_t>(VecSize) &&
            IsAligned16(grad_ptr) && IsAligned16(tensor_ptr)) {
          const int num_blocks = ChooseGridBlocks(num_elements / VecSize);
          AccumulateGradKernelVec<T, VecSize>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  grad_ptr, rate, tensor_ptr, num_elements);
          return;
        }
        const int num_blocks = ChooseGridBlocks(num_elements);
        AccumulateGradKernel<<<num_blocks, kAccumulateThreads, 0,
                               cuda_stream>>>(grad_ptr, rate, tensor_ptr,
                                              num_elements);
      },
      "CUDA AccumulateGrad");
}

template <typename TCast>
__global__ void AccumulateGradWithCastKernel(const float *grad_ptr, float rate,
                                             const float *tensor_ptr,
                                             float *out_ptr,
                                             TCast *__restrict__ cast_ptr,
                                             size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float val = tensor_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
    out_ptr[idx] = val;
    cast_ptr[idx] = common::cuda::Cast<TCast>(val);
  }
}

template <typename TCast>
__global__ void AccumulateGradWithCastInplaceVecKernel(
    const float *__restrict__ grad_ptr, float rate, float *__restrict__ acc_ptr,
    TCast *__restrict__ cast_ptr, size_t num_elements) {
  constexpr int kVec = 8;
  using Float4 = AlignedVector<float, 4>;
  using CastVec = AlignedVector<TCast, kVec>;
  const size_t num_vecs = num_elements / kVec;
  const Float4 *g_vecs = reinterpret_cast<const Float4 *>(grad_ptr);
  Float4 *a_vecs = reinterpret_cast<Float4 *>(acc_ptr);
  CastVec *c_vecs = reinterpret_cast<CastVec *>(cast_ptr);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const Float4 g0 = g_vecs[vid * 2];
    const Float4 g1 = g_vecs[vid * 2 + 1];
    Float4 a0 = a_vecs[vid * 2];
    Float4 a1 = a_vecs[vid * 2 + 1];
    CastVec cv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v0 = a0.val[i] + common::cuda::Mul(g0.val[i], rate);
      const float v1 = a1.val[i] + common::cuda::Mul(g1.val[i], rate);
      a0.val[i] = v0;
      a1.val[i] = v1;
      cv.val[i] = common::cuda::Cast<TCast>(v0);
      cv.val[i + 4] = common::cuda::Cast<TCast>(v1);
    }
    a_vecs[vid * 2] = a0;
    a_vecs[vid * 2 + 1] = a1;
    c_vecs[vid] = cv;
  }
  const size_t tail_start = num_vecs * kVec;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float val = acc_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
    acc_ptr[idx] = val;
    cast_ptr[idx] = common::cuda::Cast<TCast>(val);
  }
}

template <typename TCast>
__global__ void AccumulateGradWithCastOutplaceVecKernel(
    const float *grad_ptr, float rate, const float *tensor_ptr,
    float *__restrict__ out_ptr, TCast *__restrict__ cast_ptr,
    size_t num_elements) {
  constexpr int kVec = 8;
  using Float4 = AlignedVector<float, 4>;
  using CastVec = AlignedVector<TCast, kVec>;
  const size_t num_vecs = num_elements / kVec;
  const Float4 *g_vecs = reinterpret_cast<const Float4 *>(grad_ptr);
  const Float4 *t_vecs = reinterpret_cast<const Float4 *>(tensor_ptr);
  Float4 *o_vecs = reinterpret_cast<Float4 *>(out_ptr);
  CastVec *c_vecs = reinterpret_cast<CastVec *>(cast_ptr);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const Float4 g0 = g_vecs[vid * 2];
    const Float4 g1 = g_vecs[vid * 2 + 1];
    const Float4 t0 = t_vecs[vid * 2];
    const Float4 t1 = t_vecs[vid * 2 + 1];
    Float4 o0;
    Float4 o1;
    CastVec cv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v0 = t0.val[i] + common::cuda::Mul(g0.val[i], rate);
      const float v1 = t1.val[i] + common::cuda::Mul(g1.val[i], rate);
      o0.val[i] = v0;
      o1.val[i] = v1;
      cv.val[i] = common::cuda::Cast<TCast>(v0);
      cv.val[i + 4] = common::cuda::Cast<TCast>(v1);
    }
    o_vecs[vid * 2] = o0;
    o_vecs[vid * 2 + 1] = o1;
    c_vecs[vid] = cv;
  }
  const size_t tail_start = num_vecs * kVec;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float val = tensor_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
    out_ptr[idx] = val;
    cast_ptr[idx] = common::cuda::Cast<TCast>(val);
  }
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
AccumulateGradWithCast(const std::shared_ptr<Tensor> &gradient, float rate,
                       const std::shared_ptr<Tensor> &tensor,
                       DataType cast_dtype, bool allow_inplace) {
  CHECK(gradient->Dtype() == DataType::kFLOAT32 &&
        tensor->Dtype() == DataType::kFLOAT32)
      << "AccumulateGradWithCast expects FP32 inputs";
  CHECK(cast_dtype == DataType::kBFLOAT16 || cast_dtype == DataType::kFLOAT16)
      << "AccumulateGradWithCast expects BF16 or FP16 cast_dtype";
  CHECK_EQ(gradient->NumElements(), tensor->NumElements());

  const auto device = tensor->GetDevice();
  const bool shares_storage =
      tensor->GetStorage() && gradient->GetStorage() &&
      tensor->GetStorage().get() == gradient->GetStorage().get();
  const size_t num_elements = gradient->NumElements();
  const bool inplace =
      allow_inplace &&
      (num_elements == 0 ||
       ((gradient->DataPtr() != tensor->DataPtr()) && !shares_storage));
  auto out_tensor = inplace ? tensor
                            : std::make_shared<Tensor>(
                                  tensor->Dims(), DataType::kFLOAT32, device);
  auto cast_tensor =
      std::make_shared<Tensor>(tensor->Dims(), cast_dtype, device);
  if (num_elements == 0) {
    return {std::move(out_tensor), std::move(cast_tensor)};
  }
  if (inplace && tensor->GetStorage()) {
    tensor->GetStorage()->BumpVersion();
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const float *grad_ptr = static_cast<const float *>(gradient->DataPtr());
  const float *tensor_ptr = static_cast<const float *>(tensor->DataPtr());
  float *out_ptr = static_cast<float *>(out_tensor->DataPtr());
  constexpr size_t kVec = 8;

  auto launch = [&](auto *cast_ptr) {
    using TCast = std::remove_pointer_t<decltype(cast_ptr)>;
    if (num_elements >= kVec && IsAligned16(grad_ptr) &&
        IsAligned16(tensor_ptr) && IsAligned16(out_ptr) &&
        IsAligned16(cast_ptr)) {
      const int num_blocks = ChooseGridBlocks(num_elements / kVec);
      if (inplace) {
        AccumulateGradWithCastInplaceVecKernel<TCast>
            <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                grad_ptr, rate, out_ptr, cast_ptr, num_elements);
      } else {
        AccumulateGradWithCastOutplaceVecKernel<TCast>
            <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                grad_ptr, rate, tensor_ptr, out_ptr, cast_ptr, num_elements);
      }
      return;
    }
    const int num_blocks = ChooseGridBlocks(num_elements);
    AccumulateGradWithCastKernel<TCast>
        <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
            grad_ptr, rate, tensor_ptr, out_ptr, cast_ptr, num_elements);
  };

  if (cast_dtype == DataType::kBFLOAT16) {
    launch(static_cast<nv_bfloat16 *>(cast_tensor->DataPtr()));
  } else {
    launch(static_cast<__half *>(cast_tensor->DataPtr()));
  }
  return {std::move(out_tensor), std::move(cast_tensor)};
}

template <typename T>
__global__ void AdamAccumulateGradKernel(
    const T *__restrict__ grad_data, T *__restrict__ param_data,
    size_t num_elements, T *__restrict__ m_data, T *__restrict__ v_data,
    float beta1, float beta2, float eps, const float step_size,
    const float inv_bc_v) {
  const T beta1_t = common::cuda::Cast<T>(beta1);
  const T one_minus_beta1_t = common::cuda::Cast<T>(1 - beta1);
  const T beta2_t = common::cuda::Cast<T>(beta2);
  const T one_minus_beta2_t = common::cuda::Cast<T>(1 - beta2);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const T g = grad_data[idx];
    const T m_val =
        common::cuda::Fma(beta1_t, m_data[idx], one_minus_beta1_t * g);
    const T v_val =
        common::cuda::Fma(beta2_t, v_data[idx], one_minus_beta2_t * g * g);
    m_data[idx] = m_val;
    v_data[idx] = v_val;

    const float m_f = common::cuda::Cast<float>(m_val);
    const float v_hat = common::cuda::Cast<float>(v_val) * inv_bc_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>((step_size * m_f) *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

template <typename T, int VecSize>
__global__ void AdamAccumulateGradKernelVec(
    const T *__restrict__ grad_data, T *__restrict__ param_data,
    size_t num_elements, T *__restrict__ m_data, T *__restrict__ v_data,
    float beta1, float beta2, float eps, const float step_size,
    const float inv_bc_v) {
  using VecT = AlignedVector<T, VecSize>;
  const T beta1_t = common::cuda::Cast<T>(beta1);
  const T one_minus_beta1_t = common::cuda::Cast<T>(1 - beta1);
  const T beta2_t = common::cuda::Cast<T>(beta2);
  const T one_minus_beta2_t = common::cuda::Cast<T>(1 - beta2);
  const size_t num_vecs = num_elements / VecSize;
  const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_data);
  VecT *p_vecs = reinterpret_cast<VecT *>(param_data);
  VecT *m_vecs = reinterpret_cast<VecT *>(m_data);
  VecT *v_vecs = reinterpret_cast<VecT *>(v_data);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const VecT g_vec = g_vecs[vid];
    VecT m_vec = m_vecs[vid];
    VecT v_vec = v_vecs[vid];
    VecT p_vec = p_vecs[vid];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const T g = g_vec.val[i];
      const T m_val =
          common::cuda::Fma(beta1_t, m_vec.val[i], one_minus_beta1_t * g);
      const T v_val =
          common::cuda::Fma(beta2_t, v_vec.val[i], one_minus_beta2_t * g * g);
      m_vec.val[i] = m_val;
      v_vec.val[i] = v_val;

      const float m_f = common::cuda::Cast<float>(m_val);
      const float v_hat = common::cuda::Cast<float>(v_val) * inv_bc_v;

      p_vec.val[i] = common::cuda::Sub(
          p_vec.val[i],
          common::cuda::Cast<T>((step_size * m_f) *
                                __frcp_rn(__fsqrt_rn(v_hat) + eps)));
    }
    m_vecs[vid] = m_vec;
    v_vecs[vid] = v_vec;
    p_vecs[vid] = p_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const T g = grad_data[idx];
    const T m_val =
        common::cuda::Fma(beta1_t, m_data[idx], one_minus_beta1_t * g);
    const T v_val =
        common::cuda::Fma(beta2_t, v_data[idx], one_minus_beta2_t * g * g);
    m_data[idx] = m_val;
    v_data[idx] = v_val;

    const float m_f = common::cuda::Cast<float>(m_val);
    const float v_hat = common::cuda::Cast<float>(v_val) * inv_bc_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>((step_size * m_f) *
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
  if (param->GetStorage()) {
    param->GetStorage()->BumpVersion();
  }
  if (m->GetStorage()) {
    m->GetStorage()->BumpVersion();
  }
  if (v->GetStorage()) {
    v->GetStorage()->BumpVersion();
  }

  const AdamBiasParams bias =
      ComputeAdamBiasParams(learning_rate, beta1, beta2, t);

  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        constexpr int VecSize = kAccumulateVecSize<T>;
        const T *grad_ptr = static_cast<const T *>(grad->DataPtr());
        T *param_ptr = static_cast<T *>(param->DataPtr());
        T *m_ptr = static_cast<T *>(m->DataPtr());
        T *v_ptr = static_cast<T *>(v->DataPtr());
        if (num_elements >= static_cast<size_t>(VecSize) &&
            IsAligned16(grad_ptr) && IsAligned16(param_ptr) &&
            IsAligned16(m_ptr) && IsAligned16(v_ptr)) {
          const int num_blocks = ChooseGridBlocks(num_elements / VecSize);
          AdamAccumulateGradKernelVec<T, VecSize>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  grad_ptr, param_ptr, num_elements, m_ptr, v_ptr, beta1, beta2,
                  eps, bias.step_size, bias.inv_bc_v);
          return;
        }
        const int num_blocks = ChooseGridBlocks(num_elements);
        AdamAccumulateGradKernel<<<num_blocks, kAccumulateThreads, 0,
                                   cuda_stream>>>(
            grad_ptr, param_ptr, num_elements, m_ptr, v_ptr, beta1, beta2, eps,
            bias.step_size, bias.inv_bc_v);
      },
      "CUDA AdamAccumulateGrad");
}

template <typename T, int VecSize>
__global__ void MultiTensorAccumulateGradKernelVec(MultiTensorSgdChunk<T> chunk,
                                                   float rate) {
  using VecT = AlignedVector<T, VecSize>;
  const uint32_t bid = blockIdx.x;
  const int ti = FindChunkTensor(chunk.prefix_blocks, chunk.count, bid);
  const uint32_t base_block = chunk.prefix_blocks[ti];
  const uint32_t local_blocks = chunk.prefix_blocks[ti + 1] - base_block;
  const uint32_t local_bid = bid - base_block;
  const T *__restrict__ grad_ptr = chunk.grads[ti];
  T *__restrict__ tensor_ptr = chunk.params[ti];
  const size_t num_elements = chunk.numels[ti];
  const T rate_t = common::cuda::Cast<T>(rate);
  const size_t num_vecs = num_elements / VecSize;
  const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_ptr);
  VecT *t_vecs = reinterpret_cast<VecT *>(tensor_ptr);
  const size_t grid_stride = static_cast<size_t>(local_blocks) * blockDim.x;
  const size_t tid0 = static_cast<size_t>(local_bid) * blockDim.x + threadIdx.x;
  for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
    const VecT g_vec = g_vecs[vid];
    VecT t_vec = t_vecs[vid];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      t_vec.val[i] += common::cuda::Mul(g_vec.val[i], rate_t);
    }
    t_vecs[vid] = t_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + tid0; idx < num_elements; idx += grid_stride) {
    tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate_t);
  }
}

void MultiTensorAccumulateGrad(
    const std::vector<std::shared_ptr<Tensor>> *grads, float rate,
    const std::vector<std::shared_ptr<Tensor>> *params) {
  if (grads == nullptr || params == nullptr || grads->empty()) {
    return;
  }
  const auto device = (*params)[0]->GetDevice();
  const auto dtype = (*params)[0]->Dtype();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        constexpr int VecSize = kAccumulateVecSize<T>;
        MultiTensorSgdChunk<T> chunk;
        auto flush = [&]() {
          if (chunk.count == 0) {
            return;
          }
          const int total_blocks =
              static_cast<int>(chunk.prefix_blocks[chunk.count]);
          MultiTensorAccumulateGradKernelVec<T, VecSize>
              <<<total_blocks, kAccumulateThreads, 0, cuda_stream>>>(chunk,
                                                                     rate);
          chunk.count = 0;
          chunk.prefix_blocks[0] = 0;
        };
        for (size_t i = 0; i < grads->size(); ++i) {
          const size_t numel = (*grads)[i]->NumElements();
          if (numel == 0) {
            continue;
          }
          if ((*params)[i]->GetStorage()) {
            (*params)[i]->GetStorage()->BumpVersion();
          }
          const T *g_ptr = static_cast<const T *>((*grads)[i]->DataPtr());
          T *p_ptr = static_cast<T *>((*params)[i]->DataPtr());
          if (numel < static_cast<size_t>(VecSize) || !IsAligned16(g_ptr) ||
              !IsAligned16(p_ptr) || g_ptr == p_ptr) {
            const int num_blocks = ChooseGridBlocks(numel);
            AccumulateGradKernel<<<num_blocks, kAccumulateThreads, 0,
                                   cuda_stream>>>(g_ptr, rate, p_ptr, numel);
            continue;
          }
          const size_t work = numel / VecSize;
          const size_t needed =
              (work + kAccumulateThreads - 1) / kAccumulateThreads;
          if (needed >= kMultiTensorDirectThreshold) {
            const int num_blocks = ChooseGridBlocks(work);
            AccumulateGradKernelVec<T, VecSize>
                <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                    g_ptr, rate, p_ptr, numel);
            continue;
          }
          const uint32_t t_blocks = static_cast<uint32_t>(
              std::min(needed, kMultiTensorMaxBlocksPerTensor));
          if (chunk.count == kMultiTensorSgdChunk ||
              static_cast<size_t>(chunk.prefix_blocks[chunk.count]) + t_blocks >
                  kMaxAccumulateBlocks) {
            flush();
          }
          const int idx = chunk.count;
          chunk.grads[idx] = g_ptr;
          chunk.params[idx] = p_ptr;
          chunk.numels[idx] = numel;
          chunk.prefix_blocks[idx + 1] = chunk.prefix_blocks[idx] + t_blocks;
          chunk.count = idx + 1;
        }
        flush();
      },
      "CUDA MultiTensorAccumulateGrad");
}

template <typename T, int VecSize>
__global__ void MultiTensorAdamAccumulateGradKernelVec(
    MultiTensorAdamChunk<T> chunk, float beta1, float beta2, float eps,
    const float step_size, const float inv_bc_v) {
  using VecT = AlignedVector<T, VecSize>;
  const uint32_t bid = blockIdx.x;
  const int ti = FindChunkTensor(chunk.prefix_blocks, chunk.count, bid);
  const uint32_t base_block = chunk.prefix_blocks[ti];
  const uint32_t local_blocks = chunk.prefix_blocks[ti + 1] - base_block;
  const uint32_t local_bid = bid - base_block;
  const T *__restrict__ grad_data = chunk.grads[ti];
  T *__restrict__ param_data = chunk.params[ti];
  T *__restrict__ m_data = chunk.ms[ti];
  T *__restrict__ v_data = chunk.vs[ti];
  const size_t num_elements = chunk.numels[ti];
  const T beta1_t = common::cuda::Cast<T>(beta1);
  const T one_minus_beta1_t = common::cuda::Cast<T>(1 - beta1);
  const T beta2_t = common::cuda::Cast<T>(beta2);
  const T one_minus_beta2_t = common::cuda::Cast<T>(1 - beta2);
  const size_t num_vecs = num_elements / VecSize;
  const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_data);
  VecT *p_vecs = reinterpret_cast<VecT *>(param_data);
  VecT *m_vecs = reinterpret_cast<VecT *>(m_data);
  VecT *v_vecs = reinterpret_cast<VecT *>(v_data);
  const size_t grid_stride = static_cast<size_t>(local_blocks) * blockDim.x;
  const size_t tid0 = static_cast<size_t>(local_bid) * blockDim.x + threadIdx.x;
  for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
    const VecT g_vec = g_vecs[vid];
    VecT m_vec = m_vecs[vid];
    VecT v_vec = v_vecs[vid];
    VecT p_vec = p_vecs[vid];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const T g = g_vec.val[i];
      const T m_val =
          common::cuda::Fma(beta1_t, m_vec.val[i], one_minus_beta1_t * g);
      const T v_val =
          common::cuda::Fma(beta2_t, v_vec.val[i], one_minus_beta2_t * g * g);
      m_vec.val[i] = m_val;
      v_vec.val[i] = v_val;
      const float m_f = common::cuda::Cast<float>(m_val);
      const float v_hat = common::cuda::Cast<float>(v_val) * inv_bc_v;
      p_vec.val[i] = common::cuda::Sub(
          p_vec.val[i],
          common::cuda::Cast<T>((step_size * m_f) *
                                __frcp_rn(__fsqrt_rn(v_hat) + eps)));
    }
    m_vecs[vid] = m_vec;
    v_vecs[vid] = v_vec;
    p_vecs[vid] = p_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + tid0; idx < num_elements; idx += grid_stride) {
    const T g = grad_data[idx];
    const T m_val =
        common::cuda::Fma(beta1_t, m_data[idx], one_minus_beta1_t * g);
    const T v_val =
        common::cuda::Fma(beta2_t, v_data[idx], one_minus_beta2_t * g * g);
    m_data[idx] = m_val;
    v_data[idx] = v_val;
    const float m_f = common::cuda::Cast<float>(m_val);
    const float v_hat = common::cuda::Cast<float>(v_val) * inv_bc_v;
    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>((step_size * m_f) *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void MultiTensorAdamAccumulateGrad(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *ms,
    const std::vector<std::shared_ptr<Tensor>> *vs, float learning_rate,
    float beta1, float beta2, float eps, int64_t t) {
  if (grads == nullptr || params == nullptr || ms == nullptr || vs == nullptr ||
      grads->empty()) {
    return;
  }
  const AdamBiasParams bias =
      ComputeAdamBiasParams(learning_rate, beta1, beta2, t);
  const auto device = (*params)[0]->GetDevice();
  const auto dtype = (*params)[0]->Dtype();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        constexpr int VecSize = kAccumulateVecSize<T>;
        MultiTensorAdamChunk<T> chunk;
        auto flush = [&]() {
          if (chunk.count == 0) {
            return;
          }
          const int total_blocks =
              static_cast<int>(chunk.prefix_blocks[chunk.count]);
          MultiTensorAdamAccumulateGradKernelVec<T, VecSize>
              <<<total_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  chunk, beta1, beta2, eps, bias.step_size, bias.inv_bc_v);
          chunk.count = 0;
          chunk.prefix_blocks[0] = 0;
        };
        for (size_t i = 0; i < grads->size(); ++i) {
          const size_t numel = (*grads)[i]->NumElements();
          if (numel == 0) {
            continue;
          }
          if ((*params)[i]->GetStorage()) {
            (*params)[i]->GetStorage()->BumpVersion();
          }
          if ((*ms)[i]->GetStorage()) {
            (*ms)[i]->GetStorage()->BumpVersion();
          }
          if ((*vs)[i]->GetStorage()) {
            (*vs)[i]->GetStorage()->BumpVersion();
          }
          const T *g_ptr = static_cast<const T *>((*grads)[i]->DataPtr());
          T *p_ptr = static_cast<T *>((*params)[i]->DataPtr());
          T *m_ptr = static_cast<T *>((*ms)[i]->DataPtr());
          T *v_ptr = static_cast<T *>((*vs)[i]->DataPtr());
          const bool distinct =
              (p_ptr != g_ptr && p_ptr != m_ptr && p_ptr != v_ptr &&
               m_ptr != v_ptr && m_ptr != g_ptr && v_ptr != g_ptr);
          if (numel < static_cast<size_t>(VecSize) || !IsAligned16(g_ptr) ||
              !IsAligned16(p_ptr) || !IsAligned16(m_ptr) ||
              !IsAligned16(v_ptr) || !distinct) {
            const int num_blocks = ChooseGridBlocks(numel);
            AdamAccumulateGradKernel<<<num_blocks, kAccumulateThreads, 0,
                                       cuda_stream>>>(
                g_ptr, p_ptr, numel, m_ptr, v_ptr, beta1, beta2, eps,
                bias.step_size, bias.inv_bc_v);
            continue;
          }
          const size_t work = numel / VecSize;
          const size_t needed =
              (work + kAccumulateThreads - 1) / kAccumulateThreads;
          if (needed >= kMultiTensorDirectThreshold) {
            const int num_blocks = ChooseGridBlocks(work);
            AdamAccumulateGradKernelVec<T, VecSize>
                <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                    g_ptr, p_ptr, numel, m_ptr, v_ptr, beta1, beta2, eps,
                    bias.step_size, bias.inv_bc_v);
            continue;
          }
          const uint32_t t_blocks = static_cast<uint32_t>(
              std::min(needed, kMultiTensorMaxBlocksPerTensor));
          if (chunk.count == kMultiTensorAdamChunk ||
              static_cast<size_t>(chunk.prefix_blocks[chunk.count]) + t_blocks >
                  kMaxAccumulateBlocks) {
            flush();
          }
          const int idx = chunk.count;
          chunk.grads[idx] = g_ptr;
          chunk.params[idx] = p_ptr;
          chunk.ms[idx] = m_ptr;
          chunk.vs[idx] = v_ptr;
          chunk.numels[idx] = numel;
          chunk.prefix_blocks[idx + 1] = chunk.prefix_blocks[idx] + t_blocks;
          chunk.count = idx + 1;
        }
        flush();
      },
      "CUDA MultiTensorAdamAccumulateGrad");
}

template <typename TShadow>
__global__ void AccumulateGradShadowKernel(const float *__restrict__ grad_ptr,
                                           float rate,
                                           float *__restrict__ tensor_ptr,
                                           TShadow *__restrict__ shadow_ptr,
                                           size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float val = tensor_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
    tensor_ptr[idx] = val;
    shadow_ptr[idx] = common::cuda::Cast<TShadow>(val);
  }
}

template <typename TShadow>
__global__ void AccumulateGradShadowKernelVec(
    const float *__restrict__ grad_ptr, float rate,
    float *__restrict__ tensor_ptr, TShadow *__restrict__ shadow_ptr,
    size_t num_elements) {
  constexpr int VecSize = 4;
  using VecF = AlignedVector<float, VecSize>;
  using VecS = AlignedVector<TShadow, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const VecF *g_vecs = reinterpret_cast<const VecF *>(grad_ptr);
  VecF *t_vecs = reinterpret_cast<VecF *>(tensor_ptr);
  VecS *s_vecs = reinterpret_cast<VecS *>(shadow_ptr);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const VecF g_vec = g_vecs[vid];
    VecF t_vec = t_vecs[vid];
    VecS s_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      t_vec.val[i] += common::cuda::Mul(g_vec.val[i], rate);
      s_vec.val[i] = common::cuda::Cast<TShadow>(t_vec.val[i]);
    }
    t_vecs[vid] = t_vec;
    s_vecs[vid] = s_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float val = tensor_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
    tensor_ptr[idx] = val;
    shadow_ptr[idx] = common::cuda::Cast<TShadow>(val);
  }
}

template <typename TShadow>
__global__ void MultiTensorAccumulateGradShadowKernelVec(
    MultiTensorSgdShadowChunk<TShadow> chunk, float rate) {
  constexpr int VecSize = 4;
  using VecF = AlignedVector<float, VecSize>;
  using VecS = AlignedVector<TShadow, VecSize>;
  const uint32_t bid = blockIdx.x;
  const int ti = FindChunkTensor(chunk.prefix_blocks, chunk.count, bid);
  const uint32_t base_block = chunk.prefix_blocks[ti];
  const uint32_t local_blocks = chunk.prefix_blocks[ti + 1] - base_block;
  const uint32_t local_bid = bid - base_block;
  const float *__restrict__ grad_ptr = chunk.grads[ti];
  float *__restrict__ tensor_ptr = chunk.params[ti];
  TShadow *__restrict__ shadow_ptr = chunk.shadows[ti];
  const size_t num_elements = chunk.numels[ti];
  const size_t num_vecs = num_elements / VecSize;
  const VecF *g_vecs = reinterpret_cast<const VecF *>(grad_ptr);
  VecF *t_vecs = reinterpret_cast<VecF *>(tensor_ptr);
  const size_t grid_stride = static_cast<size_t>(local_blocks) * blockDim.x;
  const size_t tid0 = static_cast<size_t>(local_bid) * blockDim.x + threadIdx.x;
  if (shadow_ptr != nullptr) {
    VecS *s_vecs = reinterpret_cast<VecS *>(shadow_ptr);
    for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
      const VecF g_vec = g_vecs[vid];
      VecF t_vec = t_vecs[vid];
      VecS s_vec;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        t_vec.val[i] += common::cuda::Mul(g_vec.val[i], rate);
        s_vec.val[i] = common::cuda::Cast<TShadow>(t_vec.val[i]);
      }
      t_vecs[vid] = t_vec;
      s_vecs[vid] = s_vec;
    }
    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid0; idx < num_elements;
         idx += grid_stride) {
      const float val =
          tensor_ptr[idx] + common::cuda::Mul(grad_ptr[idx], rate);
      tensor_ptr[idx] = val;
      shadow_ptr[idx] = common::cuda::Cast<TShadow>(val);
    }
  } else {
    for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
      const VecF g_vec = g_vecs[vid];
      VecF t_vec = t_vecs[vid];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        t_vec.val[i] += common::cuda::Mul(g_vec.val[i], rate);
      }
      t_vecs[vid] = t_vec;
    }
    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid0; idx < num_elements;
         idx += grid_stride) {
      tensor_ptr[idx] += common::cuda::Mul(grad_ptr[idx], rate);
    }
  }
}

void MultiTensorAccumulateGradWithShadow(
    const std::vector<std::shared_ptr<Tensor>> *grads, float rate,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<void *> *shadow_ptrs, DataType shadow_dtype) {
  if (grads == nullptr || params == nullptr || shadow_ptrs == nullptr ||
      grads->empty()) {
    return;
  }
  CHECK_EQ(grads->size(), params->size());
  CHECK_EQ(params->size(), shadow_ptrs->size());
  CHECK((*params)[0]->Dtype() == DataType::kFLOAT32)
      << "MultiTensorAccumulateGradWithShadow expects FP32 params";
  CHECK(shadow_dtype == DataType::kBFLOAT16 ||
        shadow_dtype == DataType::kFLOAT16)
      << "MultiTensorAccumulateGradWithShadow expects BF16 or FP16 shadow";
  const auto device = (*params)[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto run = [&]<typename TShadow>() {
    constexpr int VecSize = 4;
    MultiTensorSgdShadowChunk<TShadow> chunk;
    auto flush = [&]() {
      if (chunk.count == 0) {
        return;
      }
      const int total_blocks =
          static_cast<int>(chunk.prefix_blocks[chunk.count]);
      MultiTensorAccumulateGradShadowKernelVec<TShadow>
          <<<total_blocks, kAccumulateThreads, 0, cuda_stream>>>(chunk, rate);
      chunk.count = 0;
      chunk.prefix_blocks[0] = 0;
    };
    for (size_t i = 0; i < grads->size(); ++i) {
      const size_t numel = (*grads)[i]->NumElements();
      if (numel == 0) {
        continue;
      }
      TShadow *s_ptr = static_cast<TShadow *>((*shadow_ptrs)[i]);
      if (s_ptr == nullptr && (*params)[i]->GetStorage()) {
        (*params)[i]->GetStorage()->BumpVersion();
      }
      const float *g_ptr = static_cast<const float *>((*grads)[i]->DataPtr());
      float *p_ptr = static_cast<float *>((*params)[i]->DataPtr());
      const bool aligned = numel >= static_cast<size_t>(VecSize) &&
                           IsAligned16(g_ptr) && IsAligned16(p_ptr) &&
                           (s_ptr == nullptr || IsAligned8(s_ptr)) &&
                           g_ptr != p_ptr;
      if (!aligned) {
        const int num_blocks = ChooseGridBlocks(numel);
        if (s_ptr != nullptr) {
          AccumulateGradShadowKernel<TShadow>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, rate, p_ptr, s_ptr, numel);
        } else {
          AccumulateGradKernel<float>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, rate, p_ptr, numel);
        }
        continue;
      }
      const size_t work = numel / VecSize;
      const size_t needed =
          (work + kAccumulateThreads - 1) / kAccumulateThreads;
      if (needed >= kMultiTensorDirectThreshold) {
        const int num_blocks = ChooseGridBlocks(work);
        if (s_ptr != nullptr) {
          AccumulateGradShadowKernelVec<TShadow>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, rate, p_ptr, s_ptr, numel);
        } else {
          AccumulateGradKernelVec<float, VecSize>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, rate, p_ptr, numel);
        }
        continue;
      }
      const uint32_t t_blocks = static_cast<uint32_t>(
          std::min(needed, kMultiTensorMaxBlocksPerTensor));
      if (chunk.count == kMultiTensorSgdShadowChunk ||
          static_cast<size_t>(chunk.prefix_blocks[chunk.count]) + t_blocks >
              kMaxAccumulateBlocks) {
        flush();
      }
      const int idx = chunk.count;
      chunk.grads[idx] = g_ptr;
      chunk.params[idx] = p_ptr;
      chunk.shadows[idx] = s_ptr;
      chunk.numels[idx] = numel;
      chunk.prefix_blocks[idx + 1] = chunk.prefix_blocks[idx] + t_blocks;
      chunk.count = idx + 1;
    }
    flush();
  };

  if (shadow_dtype == DataType::kBFLOAT16) {
    run.template operator()<nv_bfloat16>();
  } else {
    run.template operator()<__half>();
  }
}

template <typename TShadow>
__global__ void AdamAccumulateGradShadowKernel(
    const float *__restrict__ grad_data, float *__restrict__ param_data,
    size_t num_elements, float *__restrict__ m_data, float *__restrict__ v_data,
    TShadow *__restrict__ shadow_data, float beta1, float beta2, float eps,
    const float step_size, const float inv_bc_v) {
  const float one_minus_beta1 = 1 - beta1;
  const float one_minus_beta2 = 1 - beta2;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float g = grad_data[idx];
    const float m_val =
        common::cuda::Fma(beta1, m_data[idx], one_minus_beta1 * g);
    const float v_val =
        common::cuda::Fma(beta2, v_data[idx], one_minus_beta2 * g * g);
    m_data[idx] = m_val;
    v_data[idx] = v_val;
    const float v_hat = v_val * inv_bc_v;
    const float new_p = common::cuda::Sub(
        param_data[idx],
        (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
    param_data[idx] = new_p;
    shadow_data[idx] = common::cuda::Cast<TShadow>(new_p);
  }
}

template <typename TShadow>
__global__ void AdamAccumulateGradShadowKernelVec(
    const float *__restrict__ grad_data, float *__restrict__ param_data,
    size_t num_elements, float *__restrict__ m_data, float *__restrict__ v_data,
    TShadow *__restrict__ shadow_data, float beta1, float beta2, float eps,
    const float step_size, const float inv_bc_v) {
  constexpr int VecSize = 4;
  using VecF = AlignedVector<float, VecSize>;
  using VecS = AlignedVector<TShadow, VecSize>;
  const float one_minus_beta1 = 1 - beta1;
  const float one_minus_beta2 = 1 - beta2;
  const size_t num_vecs = num_elements / VecSize;
  const VecF *g_vecs = reinterpret_cast<const VecF *>(grad_data);
  VecF *p_vecs = reinterpret_cast<VecF *>(param_data);
  VecF *m_vecs = reinterpret_cast<VecF *>(m_data);
  VecF *v_vecs = reinterpret_cast<VecF *>(v_data);
  VecS *s_vecs = reinterpret_cast<VecS *>(shadow_data);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const VecF g_vec = g_vecs[vid];
    VecF m_vec = m_vecs[vid];
    VecF v_vec = v_vecs[vid];
    VecF p_vec = p_vecs[vid];
    VecS s_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const float g = g_vec.val[i];
      const float m_val =
          common::cuda::Fma(beta1, m_vec.val[i], one_minus_beta1 * g);
      const float v_val =
          common::cuda::Fma(beta2, v_vec.val[i], one_minus_beta2 * g * g);
      m_vec.val[i] = m_val;
      v_vec.val[i] = v_val;
      const float v_hat = v_val * inv_bc_v;
      const float new_p = common::cuda::Sub(
          p_vec.val[i],
          (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
      p_vec.val[i] = new_p;
      s_vec.val[i] = common::cuda::Cast<TShadow>(new_p);
    }
    m_vecs[vid] = m_vec;
    v_vecs[vid] = v_vec;
    p_vecs[vid] = p_vec;
    s_vecs[vid] = s_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const float g = grad_data[idx];
    const float m_val =
        common::cuda::Fma(beta1, m_data[idx], one_minus_beta1 * g);
    const float v_val =
        common::cuda::Fma(beta2, v_data[idx], one_minus_beta2 * g * g);
    m_data[idx] = m_val;
    v_data[idx] = v_val;
    const float v_hat = v_val * inv_bc_v;
    const float new_p = common::cuda::Sub(
        param_data[idx],
        (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
    param_data[idx] = new_p;
    shadow_data[idx] = common::cuda::Cast<TShadow>(new_p);
  }
}

template <typename TShadow>
__global__ void MultiTensorAdamAccumulateGradShadowKernelVec(
    MultiTensorAdamShadowChunk<TShadow> chunk, float beta1, float beta2,
    float eps, const float step_size, const float inv_bc_v) {
  constexpr int VecSize = 4;
  using VecF = AlignedVector<float, VecSize>;
  using VecS = AlignedVector<TShadow, VecSize>;
  const uint32_t bid = blockIdx.x;
  const int ti = FindChunkTensor(chunk.prefix_blocks, chunk.count, bid);
  const uint32_t base_block = chunk.prefix_blocks[ti];
  const uint32_t local_blocks = chunk.prefix_blocks[ti + 1] - base_block;
  const uint32_t local_bid = bid - base_block;
  const float *__restrict__ grad_data = chunk.grads[ti];
  float *__restrict__ param_data = chunk.params[ti];
  float *__restrict__ m_data = chunk.ms[ti];
  float *__restrict__ v_data = chunk.vs[ti];
  TShadow *__restrict__ shadow_data = chunk.shadows[ti];
  const size_t num_elements = chunk.numels[ti];
  const float one_minus_beta1 = 1 - beta1;
  const float one_minus_beta2 = 1 - beta2;
  const size_t num_vecs = num_elements / VecSize;
  const VecF *g_vecs = reinterpret_cast<const VecF *>(grad_data);
  VecF *p_vecs = reinterpret_cast<VecF *>(param_data);
  VecF *m_vecs = reinterpret_cast<VecF *>(m_data);
  VecF *v_vecs = reinterpret_cast<VecF *>(v_data);
  const size_t grid_stride = static_cast<size_t>(local_blocks) * blockDim.x;
  const size_t tid0 = static_cast<size_t>(local_bid) * blockDim.x + threadIdx.x;
  if (shadow_data != nullptr) {
    VecS *s_vecs = reinterpret_cast<VecS *>(shadow_data);
    for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
      const VecF g_vec = g_vecs[vid];
      VecF m_vec = m_vecs[vid];
      VecF v_vec = v_vecs[vid];
      VecF p_vec = p_vecs[vid];
      VecS s_vec;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const float g = g_vec.val[i];
        const float m_val =
            common::cuda::Fma(beta1, m_vec.val[i], one_minus_beta1 * g);
        const float v_val =
            common::cuda::Fma(beta2, v_vec.val[i], one_minus_beta2 * g * g);
        m_vec.val[i] = m_val;
        v_vec.val[i] = v_val;
        const float v_hat = v_val * inv_bc_v;
        const float new_p = common::cuda::Sub(
            p_vec.val[i],
            (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
        p_vec.val[i] = new_p;
        s_vec.val[i] = common::cuda::Cast<TShadow>(new_p);
      }
      m_vecs[vid] = m_vec;
      v_vecs[vid] = v_vec;
      p_vecs[vid] = p_vec;
      s_vecs[vid] = s_vec;
    }
    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid0; idx < num_elements;
         idx += grid_stride) {
      const float g = grad_data[idx];
      const float m_val =
          common::cuda::Fma(beta1, m_data[idx], one_minus_beta1 * g);
      const float v_val =
          common::cuda::Fma(beta2, v_data[idx], one_minus_beta2 * g * g);
      m_data[idx] = m_val;
      v_data[idx] = v_val;
      const float v_hat = v_val * inv_bc_v;
      const float new_p = common::cuda::Sub(
          param_data[idx],
          (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
      param_data[idx] = new_p;
      shadow_data[idx] = common::cuda::Cast<TShadow>(new_p);
    }
  } else {
    for (size_t vid = tid0; vid < num_vecs; vid += grid_stride) {
      const VecF g_vec = g_vecs[vid];
      VecF m_vec = m_vecs[vid];
      VecF v_vec = v_vecs[vid];
      VecF p_vec = p_vecs[vid];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const float g = g_vec.val[i];
        const float m_val =
            common::cuda::Fma(beta1, m_vec.val[i], one_minus_beta1 * g);
        const float v_val =
            common::cuda::Fma(beta2, v_vec.val[i], one_minus_beta2 * g * g);
        m_vec.val[i] = m_val;
        v_vec.val[i] = v_val;
        const float v_hat = v_val * inv_bc_v;
        p_vec.val[i] = common::cuda::Sub(
            p_vec.val[i],
            (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
      }
      m_vecs[vid] = m_vec;
      v_vecs[vid] = v_vec;
      p_vecs[vid] = p_vec;
    }
    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid0; idx < num_elements;
         idx += grid_stride) {
      const float g = grad_data[idx];
      const float m_val =
          common::cuda::Fma(beta1, m_data[idx], one_minus_beta1 * g);
      const float v_val =
          common::cuda::Fma(beta2, v_data[idx], one_minus_beta2 * g * g);
      m_data[idx] = m_val;
      v_data[idx] = v_val;
      const float v_hat = v_val * inv_bc_v;
      param_data[idx] = common::cuda::Sub(
          param_data[idx],
          (step_size * m_val) * __frcp_rn(__fsqrt_rn(v_hat) + eps));
    }
  }
}

void MultiTensorAdamAccumulateGradWithShadow(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *ms,
    const std::vector<std::shared_ptr<Tensor>> *vs,
    const std::vector<void *> *shadow_ptrs, DataType shadow_dtype,
    float learning_rate, float beta1, float beta2, float eps, int64_t t) {
  if (grads == nullptr || params == nullptr || ms == nullptr || vs == nullptr ||
      shadow_ptrs == nullptr || grads->empty()) {
    return;
  }
  CHECK_EQ(grads->size(), params->size());
  CHECK_EQ(params->size(), ms->size());
  CHECK_EQ(params->size(), vs->size());
  CHECK_EQ(params->size(), shadow_ptrs->size());
  CHECK((*params)[0]->Dtype() == DataType::kFLOAT32)
      << "MultiTensorAdamAccumulateGradWithShadow expects FP32 params";
  CHECK(shadow_dtype == DataType::kBFLOAT16 ||
        shadow_dtype == DataType::kFLOAT16)
      << "MultiTensorAdamAccumulateGradWithShadow expects BF16 or FP16 shadow";
  const AdamBiasParams bias =
      ComputeAdamBiasParams(learning_rate, beta1, beta2, t);
  const auto device = (*params)[0]->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto run = [&]<typename TShadow>() {
    constexpr int VecSize = 4;
    MultiTensorAdamShadowChunk<TShadow> chunk;
    auto flush = [&]() {
      if (chunk.count == 0) {
        return;
      }
      const int total_blocks =
          static_cast<int>(chunk.prefix_blocks[chunk.count]);
      MultiTensorAdamAccumulateGradShadowKernelVec<TShadow>
          <<<total_blocks, kAccumulateThreads, 0, cuda_stream>>>(
              chunk, beta1, beta2, eps, bias.step_size, bias.inv_bc_v);
      chunk.count = 0;
      chunk.prefix_blocks[0] = 0;
    };
    for (size_t i = 0; i < grads->size(); ++i) {
      const size_t numel = (*grads)[i]->NumElements();
      if (numel == 0) {
        continue;
      }
      TShadow *s_ptr = static_cast<TShadow *>((*shadow_ptrs)[i]);
      if (s_ptr == nullptr && (*params)[i]->GetStorage()) {
        (*params)[i]->GetStorage()->BumpVersion();
      }
      if ((*ms)[i]->GetStorage()) {
        (*ms)[i]->GetStorage()->BumpVersion();
      }
      if ((*vs)[i]->GetStorage()) {
        (*vs)[i]->GetStorage()->BumpVersion();
      }
      const float *g_ptr = static_cast<const float *>((*grads)[i]->DataPtr());
      float *p_ptr = static_cast<float *>((*params)[i]->DataPtr());
      float *m_ptr = static_cast<float *>((*ms)[i]->DataPtr());
      float *v_ptr = static_cast<float *>((*vs)[i]->DataPtr());
      const bool distinct =
          (p_ptr != g_ptr && p_ptr != m_ptr && p_ptr != v_ptr &&
           m_ptr != v_ptr && m_ptr != g_ptr && v_ptr != g_ptr);
      const bool aligned = numel >= static_cast<size_t>(VecSize) &&
                           IsAligned16(g_ptr) && IsAligned16(p_ptr) &&
                           IsAligned16(m_ptr) && IsAligned16(v_ptr) &&
                           (s_ptr == nullptr || IsAligned8(s_ptr)) && distinct;
      if (!aligned) {
        const int num_blocks = ChooseGridBlocks(numel);
        if (s_ptr != nullptr) {
          AdamAccumulateGradShadowKernel<TShadow>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, p_ptr, numel, m_ptr, v_ptr, s_ptr, beta1, beta2, eps,
                  bias.step_size, bias.inv_bc_v);
        } else {
          AdamAccumulateGradKernel<float>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, p_ptr, numel, m_ptr, v_ptr, beta1, beta2, eps,
                  bias.step_size, bias.inv_bc_v);
        }
        continue;
      }
      const size_t work = numel / VecSize;
      const size_t needed =
          (work + kAccumulateThreads - 1) / kAccumulateThreads;
      if (needed >= kMultiTensorDirectThreshold) {
        const int num_blocks = ChooseGridBlocks(work);
        if (s_ptr != nullptr) {
          AdamAccumulateGradShadowKernelVec<TShadow>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, p_ptr, numel, m_ptr, v_ptr, s_ptr, beta1, beta2, eps,
                  bias.step_size, bias.inv_bc_v);
        } else {
          AdamAccumulateGradKernelVec<float, VecSize>
              <<<num_blocks, kAccumulateThreads, 0, cuda_stream>>>(
                  g_ptr, p_ptr, numel, m_ptr, v_ptr, beta1, beta2, eps,
                  bias.step_size, bias.inv_bc_v);
        }
        continue;
      }
      const uint32_t t_blocks = static_cast<uint32_t>(
          std::min(needed, kMultiTensorMaxBlocksPerTensor));
      if (chunk.count == kMultiTensorAdamShadowChunk ||
          static_cast<size_t>(chunk.prefix_blocks[chunk.count]) + t_blocks >
              kMaxAccumulateBlocks) {
        flush();
      }
      const int idx = chunk.count;
      chunk.grads[idx] = g_ptr;
      chunk.params[idx] = p_ptr;
      chunk.ms[idx] = m_ptr;
      chunk.vs[idx] = v_ptr;
      chunk.shadows[idx] = s_ptr;
      chunk.numels[idx] = numel;
      chunk.prefix_blocks[idx + 1] = chunk.prefix_blocks[idx] + t_blocks;
      chunk.count = idx + 1;
    }
    flush();
  };

  if (shadow_dtype == DataType::kBFLOAT16) {
    run.template operator()<nv_bfloat16>();
  } else {
    run.template operator()<__half>();
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGradWithCast)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorAdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorAccumulateGradWithShadow)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(MultiTensorAdamAccumulateGradWithShadow)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
