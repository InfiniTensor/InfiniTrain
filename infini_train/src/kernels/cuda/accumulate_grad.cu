#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        AccumulateGradKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v,
                                         nv_bfloat16 *cast = nullptr) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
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
    if (cast) cast[idx] = common::cuda::Cast<nv_bfloat16>(param_data[idx]);
  }
}

namespace {
struct alignas(16) AdamFloats {
  float x[4];
};
struct alignas(8) AdamBF16 {
  nv_bfloat16 x[4];
};

__device__ __forceinline__ bool AdamZero(const AdamFloats &g) {
  unsigned bits = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) bits |= __float_as_uint(g.x[i]);
  return bits == 0;
}

// Subtracting positive zero preserves both signs of zero and normal finite
// numbers. Conservative fallback for subnormals (FTZ), NaN and infinity.
__device__ __forceinline__ bool AdamStableParam(const AdamFloats &p) {
  bool stable = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned a = __float_as_uint(p.x[i]) & 0x7fffffffu;
    stable &= a == 0 || (a >= 0x800000u && a < 0x7f800000u);
  }
  return stable;
}

template <bool Skip, bool CastWeight, bool Track = false>
__global__ void AdamPacked(
    const AdamFloats *__restrict__ gradient, AdamFloats *__restrict__ param,
    AdamFloats *__restrict__ first, AdamFloats *__restrict__ second, unsigned n,
    float lr, float beta1, float beta2, float eps, float bias1, float bias2,
    AdamBF16 *__restrict__ cast, uint8_t *__restrict__ zero_flags = nullptr,
    bool valid = false) {
  const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const auto g = gradient[j];
  auto p = param[j];
  // Track uses complete warps only. Read current parameters and gradients
  // even for a previously untouched tile. A zero gradient alone never
  // suppresses decay of existing moments.
  if constexpr (Track) {
    const bool zeros = (j % 32 != 0) || (valid && zero_flags[j / 32]);
    if (__all_sync(0xffffffffu, zeros && AdamZero(g) && AdamStableParam(p)))
      return;
  }
  auto m = first[j], v = second[j];
  if constexpr (Skip && !Track) {
    if (AdamZero(g) && AdamZero(m) && AdamZero(v) && AdamStableParam(p)) return;
  }
  AdamBF16 bf;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float dx = g.x[i];
    m.x[i] = common::cuda::Fma(beta1, m.x[i], (1 - beta1) * dx);
    v.x[i] = common::cuda::Fma(beta2, v.x[i], (1 - beta2) * dx * dx);
    const float mh = m.x[i] / bias1;
    const float vh = v.x[i] / bias2;
    p.x[i] =
        common::cuda::Sub(p.x[i], lr * mh * __frcp_rn(__fsqrt_rn(vh) + eps));
    if constexpr (CastWeight) bf.x[i] = common::cuda::Cast<nv_bfloat16>(p.x[i]);
  }
  first[j] = m;
  second[j] = v;
  param[j] = p;
  if constexpr (CastWeight) cast[j] = bf;
  if constexpr (Track) {
    const bool zero = __all_sync(0xffffffffu, AdamZero(m) && AdamZero(v));
    if (j % 32 == 0) zero_flags[j / 32] = zero;
  }
}

bool AdamIndependent(const Tensor &g, const Tensor &p, const Tensor &m,
                     const Tensor &v, const Tensor *cast, size_t n) {
  const Tensor *buffers[] = {&g, &p, &m, &v, cast};
  const int count = cast ? 5 : 4;
  for (int i = 0; i < count; ++i) {
    const auto *t = buffers[i];
    if (!t->IsContiguous() || t->NumElements() != n ||
        t->GetDevice() != p.GetDevice() ||
        t->Dtype() != (i == 4 ? DataType::kBFLOAT16 : DataType::kFLOAT32))
      return false;
    const auto start = reinterpret_cast<uintptr_t>(t->DataPtr());
    if (start % 16) return false;
    for (int k = 0; k < i; ++k) {
      const auto other = reinterpret_cast<uintptr_t>(buffers[k]->DataPtr());
      if (start < other + n * sizeof(float) &&
          other < start + n * (i == 4 ? sizeof(nv_bfloat16) : sizeof(float)))
        return false;
    }
  }
  return true;
}

// 0: original kernels, 1: vectorization only, 2: elide identity stores without
// a BF16 cache, 3: both. Restrict optimized dispatch to large dense tensors.
int AdamMode() {
  static const int mode = [] {
    const char *s = std::getenv("INFINITRAIN_ADAM_MODE");
    return s ? std::atoi(s) : 2;
  }();
  return mode;
}
}  // namespace

// The optimizer owns the flags privately; entering here with a null
// pointer initializes every flag by running a complete update.
std::shared_ptr<Tensor> AdamWithMomentFlags(std::shared_ptr<Tensor> grad,
                                            std::shared_ptr<Tensor> param,
                                            std::shared_ptr<Tensor> m,
                                            std::shared_ptr<Tensor> v,
                                            float learning_rate, float beta1,
                                            float beta2, float eps, int64_t t,
                                            std::shared_ptr<Tensor> flags) {
  const size_t count = grad->NumElements();
  if (count < (1u << 16) || count > (1ull << 32) || count % 128 ||
      !(learning_rate > 0 && std::isfinite(learning_rate) && beta1 >= 0 &&
        beta1 < 1 && beta2 >= 0 && beta2 < 1 && eps >= FLT_MIN &&
        std::isfinite(eps) && t > 0) ||
      !AdamIndependent(*grad, *param, *m, *v, nullptr, count))
    return nullptr;
  const float bias1 = 1.0f - std::pow(beta1, t);
  const float bias2 = 1.0f - std::pow(beta2, t);
  if (!(bias1 > 0 && bias2 > 0)) return nullptr;
  const auto device = grad->GetDevice();
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const bool valid = flags && flags->GetDevice() == device &&
                     flags->NumElements() == count / 128 &&
                     flags->Dtype() == DataType::kUINT8 &&
                     flags->IsContiguous();
  if (!valid)
    flags = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(count / 128)},
        DataType::kUINT8, device);
  const unsigned n = count / 4;
  AdamPacked<true, false, true><<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const AdamFloats *>(grad->DataPtr()),
      static_cast<AdamFloats *>(param->DataPtr()),
      static_cast<AdamFloats *>(m->DataPtr()),
      static_cast<AdamFloats *>(v->DataPtr()), n, learning_rate, beta1, beta2,
      eps, bias1, bias2, nullptr, static_cast<uint8_t *>(flags->DataPtr()),
      valid);
  return flags;
}

void AdamWithBFloat16Cast(const std::shared_ptr<Tensor> &grad,
                          const std::shared_ptr<Tensor> &param,
                          const std::shared_ptr<Tensor> &m,
                          const std::shared_ptr<Tensor> &v, float learning_rate,
                          float beta1, float beta2, float eps, int64_t t,
                          const std::shared_ptr<Tensor> &cast) {
  size_t num_elements = grad->NumElements();

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int mode = AdamMode();
  const bool skip = (mode & 2) && !cast && learning_rate > 0 &&
                    std::isfinite(learning_rate) && beta1 >= 0 && beta1 < 1 &&
                    beta2 >= 0 && beta2 < 1 && eps >= FLT_MIN &&
                    std::isfinite(eps) && bias_correction_m > 0 &&
                    bias_correction_v > 0;
  if (((mode & 1) || skip) && num_elements >= (1u << 16) &&
      num_elements <= (1ull << 32) && num_elements % 4 == 0 &&
      AdamIndependent(*grad, *param, *m, *v, cast.get(), num_elements)) {
    const unsigned n = num_elements / 4;
    const auto *g = static_cast<const AdamFloats *>(grad->DataPtr());
    auto *p = static_cast<AdamFloats *>(param->DataPtr());
    auto *a = static_cast<AdamFloats *>(m->DataPtr());
    auto *b = static_cast<AdamFloats *>(v->DataPtr());
    const unsigned blocks = (n + 255) / 256;
    if (cast) {
      AdamPacked<false, true><<<blocks, 256, 0, cuda_stream>>>(
          g, p, a, b, n, learning_rate, beta1, beta2, eps, bias_correction_m,
          bias_correction_v, static_cast<AdamBF16 *>(cast->DataPtr()));
    } else if (skip) {
      AdamPacked<true, false><<<blocks, 256, 0, cuda_stream>>>(
          g, p, a, b, n, learning_rate, beta1, beta2, eps, bias_correction_m,
          bias_correction_v, nullptr);
    } else {
      AdamPacked<false, false><<<blocks, 256, 0, cuda_stream>>>(
          g, p, a, b, n, learning_rate, beta1, beta2, eps, bias_correction_m,
          bias_correction_v, nullptr);
    }
    return;
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v,
            cast ? static_cast<nv_bfloat16 *>(cast->DataPtr()) : nullptr);
      },
      "CUDA AdamAccumulateGrad");
}
void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  AdamWithBFloat16Cast(grad, param, m, v, learning_rate, beta1, beta2, eps, t,
                       nullptr);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamWithBFloat16Cast)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamWithMomentFlags)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
