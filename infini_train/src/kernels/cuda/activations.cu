#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using infini_train::common::cuda::Cast;

constexpr int64_t kMaxActGrid = 65535;
constexpr float kTwoSqrt2OverPi = 1.5957691216057308f;
constexpr float kGeluCoeff = 0.044715f;
constexpr float kThreeGeluCoeff = 0.134145f;

int GetMaxActGrid(int device_idx) {
#if defined(__HPCC__)
  static std::array<std::atomic<int>, 64> cached{};
  if (device_idx >= 0 && device_idx < 64) {
    const int v = cached[device_idx].load(std::memory_order_relaxed);
    if (v > 0) {
      return v;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                               device_idx) == cudaSuccess &&
        sm_count > 0) {
      const int cap = static_cast<int>(
          std::min<int64_t>(static_cast<int64_t>(sm_count) * 16, kMaxActGrid));
      cached[device_idx].store(cap, std::memory_order_relaxed);
      return cap;
    }
  }
#else
  (void)device_idx;
#endif
  return static_cast<int>(kMaxActGrid);
}

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAlignedTo(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0ULL;
}

template <typename T, int kVec>
__device__ __forceinline__ void LoadFloatVec(const T *ptr, float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
      const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if defined(__HPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    const auto v =
        *reinterpret_cast<const AlignedVec<__nv_bfloat162, kVec / 2> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) {
      const float2 f = __bfloat1622float2(v.val[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
#else
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
#endif
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void StoreFloatVec(T *ptr, const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      AlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v;
    } else {
      AlignedVec<float, 4> v0;
      AlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if defined(__HPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    AlignedVec<__nv_bfloat162, kVec / 2> v;
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) {
      v.val[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    *reinterpret_cast<AlignedVec<__nv_bfloat162, kVec / 2> *>(ptr) = v;
#else
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
#endif
  } else {
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
  }
}

__device__ __forceinline__ float FastSigmoidNeg(float neg_z) {
  // 1 / (1 + exp(neg_z)) = 0.5 * (1 + tanh(-neg_z / 2)).
  // Preserves NaN, returns 1 for neg_z = -inf, and 0 for neg_z = +inf.
  return __frcp_rn(1.0f + __expf(neg_z));
}

__device__ __forceinline__ float EvalNewGELU(float x) {
  const float neg_two_inner =
      -kTwoSqrt2OverPi * x * fmaf(kGeluCoeff, x * x, 1.0f);
  return copysignf(x * FastSigmoidNeg(neg_two_inner), x);
}

__device__ __forceinline__ float EvalNewGELUGrad(float x, float go) {
  const float x2 = x * x;
  const float neg_two_inner = -kTwoSqrt2OverPi * x * fmaf(kGeluCoeff, x2, 1.0f);
  const float s = FastSigmoidNeg(neg_two_inner);
  const float ds = s * (1.0f - s);
  float dy = s;
  if (ds != 0.0f) {
    dy = fmaf(x * ds * kTwoSqrt2OverPi, fmaf(kThreeGeluCoeff, x2, 1.0f), s);
  }
  return go * dy;
}

template <int kVec, typename Tin, typename Tout>
__global__ void NewGELUForwardVecKernel(const Tin *__restrict__ in_ptr,
                                        Tout *__restrict__ out_ptr,
                                        int64_t numel) {
  const int64_t num_vecs = numel / kVec;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += stride) {
    const int64_t off = v * kVec;
    float xv[kVec];
    LoadFloatVec<Tin, kVec>(in_ptr + off, xv);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      xv[i] = EvalNewGELU(xv[i]);
    }
    StoreFloatVec<Tout, kVec>(out_ptr + off, xv);
  }
  if (blockIdx.x == 0) {
    const int64_t tail_start = num_vecs * kVec;
    const int64_t idx = tail_start + threadIdx.x;
    if (idx < numel) {
      out_ptr[idx] = Cast<Tout>(EvalNewGELU(Cast<float>(in_ptr[idx])));
    }
  }
}

template <typename Tin, typename Tout>
__global__ void NewGELUForwardScalarKernel(const Tin *__restrict__ in_ptr,
                                           Tout *__restrict__ out_ptr,
                                           int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    out_ptr[idx] = Cast<Tout>(EvalNewGELU(Cast<float>(in_ptr[idx])));
  }
}

template <int kVec, typename Tin, typename Tgo, typename Tgi>
__global__ void NewGELUBackwardVecKernel(const Tin *__restrict__ in_ptr,
                                         const Tgo *__restrict__ go_ptr,
                                         Tgi *__restrict__ gi_ptr,
                                         int64_t numel) {
  const int64_t num_vecs = numel / kVec;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += stride) {
    const int64_t off = v * kVec;
    float xv[kVec];
    float gov[kVec];
    LoadFloatVec<Tin, kVec>(in_ptr + off, xv);
    LoadFloatVec<Tgo, kVec>(go_ptr + off, gov);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      xv[i] = EvalNewGELUGrad(xv[i], gov[i]);
    }
    StoreFloatVec<Tgi, kVec>(gi_ptr + off, xv);
  }
  if (blockIdx.x == 0) {
    const int64_t tail_start = num_vecs * kVec;
    const int64_t idx = tail_start + threadIdx.x;
    if (idx < numel) {
      gi_ptr[idx] = Cast<Tgi>(
          EvalNewGELUGrad(Cast<float>(in_ptr[idx]), Cast<float>(go_ptr[idx])));
    }
  }
}

template <typename Tin, typename Tgo, typename Tgi>
__global__ void NewGELUBackwardScalarKernel(const Tin *__restrict__ in_ptr,
                                            const Tgo *__restrict__ go_ptr,
                                            Tgi *__restrict__ gi_ptr,
                                            int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    gi_ptr[idx] = Cast<Tgi>(
        EvalNewGELUGrad(Cast<float>(in_ptr[idx]), Cast<float>(go_ptr[idx])));
  }
}

}  // namespace

std::shared_ptr<Tensor> NewGELUForward(const std::shared_ptr<Tensor> &input,
                                       DataType out_dtype) {
  CHECK(out_dtype == input->Dtype() || out_dtype == DataType::kFLOAT32);
  auto output =
      std::make_shared<Tensor>(input->Dims(), out_dtype, input->GetDevice());
  const int64_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }

  auto in_ref = input->IsContiguous()
                    ? input
                    : input->EnsureContiguous("NewGELUForward",
                                              FallbackReason::kUnadaptedOp);
  const auto device = in_ref->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  using ActTypes =
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16>;
  core::cuda::DispatchCudaFunc<ActTypes, ActTypes>(
      {in_ref->Dtype(), out_dtype},
      [&]<typename Tin, typename Tout>() {
        const auto *in_ptr = static_cast<const Tin *>(in_ref->DataPtr());
        auto *out_ptr = static_cast<Tout *>(output->DataPtr());
        // Forward only carries 1 operand in flight (lower register pressure),
        // so kVec=8 retains 128-bit 16-bit loads and beats kVec=4 on mixed
        // bf16->fp32; backward uses kVec=4 below to avoid register pressure.
        constexpr int kVec =
            (std::is_same_v<Tin, float> && std::is_same_v<Tout, float>) ? 4 : 8;
        if (IsAlignedTo(in_ptr, std::min<size_t>(16, sizeof(Tin) * kVec)) &&
            IsAlignedTo(out_ptr, std::min<size_t>(16, sizeof(Tout) * kVec))) {
          const int64_t work = std::max<int64_t>(1, numel / kVec);
          const int max_grid = GetMaxActGrid(device.index());
          const int blocks = static_cast<int>(
              std::min<int64_t>((work + kThreads - 1) / kThreads, max_grid));
          NewGELUForwardVecKernel<kVec>
              <<<blocks, kThreads, 0, cuda_stream>>>(in_ptr, out_ptr, numel);
        } else {
          const int blocks = static_cast<int>(std::min<int64_t>(
              (numel + kThreads - 1) / kThreads, kMaxActGrid));
          NewGELUForwardScalarKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              in_ptr, out_ptr, numel);
        }
      },
      "CUDA NewGELUForward");
  CUDA_CHECK(cudaGetLastError());
  return output;
}

namespace {
std::shared_ptr<Tensor> NewGELUBackwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, DataType out_dtype,
    const char *op_name) {
  CHECK_EQ(input->NumElements(), grad_output->NumElements());
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), out_dtype, input->GetDevice());
  const int64_t numel = input->NumElements();
  if (numel == 0) {
    return grad_input;
  }

  auto in_ref =
      input->IsContiguous()
          ? input
          : input->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  auto go_ref = grad_output->IsContiguous()
                    ? grad_output
                    : grad_output->EnsureContiguous(
                          op_name, FallbackReason::kUnadaptedOp);
  const auto device = in_ref->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  using ActTypes =
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16>;
  core::cuda::DispatchCudaFunc<ActTypes, ActTypes, ActTypes>(
      {in_ref->Dtype(), go_ref->Dtype(), out_dtype},
      [&]<typename Tin, typename Tgo, typename Tgi>() {
        const auto *in_ptr = static_cast<const Tin *>(in_ref->DataPtr());
        const auto *go_ptr = static_cast<const Tgo *>(go_ref->DataPtr());
        auto *gi_ptr = static_cast<Tgi *>(grad_input->DataPtr());
        constexpr int kVec =
            (sizeof(Tin) == 2 && sizeof(Tgo) == 2 && sizeof(Tgi) == 2) ? 8 : 4;
        if (IsAlignedTo(in_ptr, sizeof(Tin) * kVec) &&
            IsAlignedTo(go_ptr, sizeof(Tgo) * kVec) &&
            IsAlignedTo(gi_ptr, sizeof(Tgi) * kVec)) {
          const int64_t work = std::max<int64_t>(1, numel / kVec);
          const int max_grid = GetMaxActGrid(device.index());
          const int blocks = static_cast<int>(
              std::min<int64_t>((work + kThreads - 1) / kThreads, max_grid));
          NewGELUBackwardVecKernel<kVec><<<blocks, kThreads, 0, cuda_stream>>>(
              in_ptr, go_ptr, gi_ptr, numel);
        } else {
          const int blocks = static_cast<int>(std::min<int64_t>(
              (numel + kThreads - 1) / kThreads, kMaxActGrid));
          NewGELUBackwardScalarKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              in_ptr, go_ptr, gi_ptr, numel);
        }
      },
      op_name);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}
}  // namespace

std::shared_ptr<Tensor> NewGELUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const DataType out_dtype =
      PromoteDataTypes(input->Dtype(), grad_output->Dtype());
  return NewGELUBackwardImpl(input, grad_output, out_dtype,
                             "CUDA NewGELUBackward");
}

std::shared_ptr<Tensor> NewGELUBackwardWithDtype(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, DataType out_dtype) {
  return NewGELUBackwardImpl(input, grad_output, out_dtype,
                             "CUDA NewGELUBackwardWithDtype");
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACTIVATION_KERNEL(NewGELUForward)
REGISTER_CUDA_ACTIVATION_KERNEL(NewGELUBackward)
REGISTER_CUDA_ACTIVATION_KERNEL(NewGELUBackwardWithDtype)

#undef REGISTER_CUDA_ACTIVATION_KERNEL
