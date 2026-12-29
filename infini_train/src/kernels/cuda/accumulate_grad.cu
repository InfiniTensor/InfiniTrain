#include <cmath>
#include <memory>
#include <optional>
#include <type_traits>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/output.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[idx] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();
  if (num_elements == 0) return;

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [&]<typename T>() {
        WriteTarget(*tensor, [&](void *dst_ptr) {
          const bool same_tensor = gradient.get() == tensor.get();
          const auto grad_read = same_tensor ? DenseInput{std::nullopt, dst_ptr}
                                             : ReadDense(gradient.get());
          AccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                 cuda_stream>>>(
              static_cast<const T *>(grad_read.data), rate,
              static_cast<T *>(dst_ptr), num_elements);
        });
      },
      "CUDA AccumulateGrad");
}

template <typename T, typename Real>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, Real learning_rate,
                                         Real beta1, Real beta2, Real eps,
                                         const Real bias_correction_m,
                                         const Real bias_correction_v) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    m_data[idx] =
        common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                          common::cuda::Cast<T>(1 - beta1) * grad_data[idx]);
    v_data[idx] = common::cuda::Fma(
        common::cuda::Cast<T>(beta2), v_data[idx],
        common::cuda::Cast<T>(1 - beta2) * grad_data[idx] * grad_data[idx]);

    const Real m_hat =
        common::cuda::Cast<Real>(m_data[idx]) / bias_correction_m;
    const Real v_hat =
        common::cuda::Cast<Real>(v_data[idx]) / bias_correction_v;

    if constexpr (std::is_same_v<Real, double>) {
      param_data[idx] -= learning_rate * m_hat / (std::sqrt(v_hat) + eps);
    } else {
      param_data[idx] = common::cuda::Sub(
          param_data[idx],
          common::cuda::Cast<T>(learning_rate * m_hat *
                                __frcp_rn(__fsqrt_rn(v_hat) + eps)));
    }
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, double learning_rate,
                        double beta1, double beta2, double eps, int64_t t) {
  LayoutPlan plan("Adam");
  PlanAdamUpdate(plan, *grad, *param, *m, *v);
  if (!grad->NumElements()) return;
  auto input = plan.PrepareRead(grad, 0);
  size_t num_elements = grad->NumElements();

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [&]<typename T>() {
        using Real =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        const Real b1 = static_cast<Real>(beta1);
        const Real b2 = static_cast<Real>(beta2);
        const Real bias_correction_m = 1 - std::pow(b1, t);
        const Real bias_correction_v = 1 - std::pow(b2, t);
        auto read = input->ReadLayout();
        auto weight = param->BeginWrite();
        auto first = m->BeginWrite();
        auto second = v->BeginWrite();
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(read.data),
            static_cast<T *>(weight.MutableDataPtr()), num_elements,
            static_cast<T *>(first.MutableDataPtr()),
            static_cast<T *>(second.MutableDataPtr()),
            static_cast<Real>(learning_rate), b1, b2, static_cast<Real>(eps),
            bias_correction_m, bias_correction_v);
      },
      "CUDA AdamAccumulateGrad");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
