#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct DenseIndex {
  __device__ size_t Offset(size_t index) const { return index; }
};

// Gradients and Adam moments are dense in logical parameter order. Specialize
// only the parameter index so dense updates keep the original address math.
template <typename Launch>
void WithParameterIndex(const Tensor &param, Launch launch) {
  if (param.IsContiguous()) {
    launch(DenseIndex{});
  } else {
    launch(MakeStridedIndex(param));
  }
}

}  // namespace

template <typename T, typename Index>
__global__ void AccumulateGradKernel(const T *grad_ptr, float rate,
                                     T *tensor_ptr, size_t num_elements,
                                     Index layout) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    tensor_ptr[layout.Offset(idx)] +=
        common::cuda::Mul(grad_ptr[idx], common::cuda::Cast<T>(rate));
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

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
        WithParameterIndex(*tensor, [&](auto layout) {
          AccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                 cuda_stream>>>(
              static_cast<const T *>(gradient->DataPtr()), rate,
              static_cast<T *>(tensor->DataPtr()), num_elements, layout);
        });
      },
      "CUDA AccumulateGrad");
}

template <typename T, typename Index>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v,
                                         Index layout) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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

    const auto offset = layout.Offset(idx);
    param_data[offset] = common::cuda::Sub(
        param_data[offset],
        common::cuda::Cast<T>(learning_rate * m_hat *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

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

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        WithParameterIndex(*param, [&](auto layout) {
          AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                     cuda_stream>>>(
              static_cast<const T *>(grad->DataPtr()),
              static_cast<T *>(param->DataPtr()), num_elements,
              static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
              learning_rate, beta1, beta2, eps, bias_correction_m,
              bias_correction_v, layout);
        });
      },
      "CUDA AdamAccumulateGrad");
}

using core::TensorAccessMode;
REGISTER_KERNEL_WITH_ACCESS(Device::DeviceType::kCUDA, AccumulateGrad,
                            AccumulateGrad,
                            (std::vector{TensorAccessMode::kRead,
                                         TensorAccessMode::kRead,
                                         TensorAccessMode::kReadWrite}),
                            OperandLayout::kContiguous,
                            OperandLayout::kContiguous, OperandLayout::kIndexed)
REGISTER_KERNEL_WITH_ACCESS(
    Device::DeviceType::kCUDA, AdamAccumulateGrad, AdamAccumulateGrad,
    (std::vector{TensorAccessMode::kRead, TensorAccessMode::kReadWrite,
                 TensorAccessMode::kReadWrite, TensorAccessMode::kReadWrite}),
    OperandLayout::kContiguous, OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cuda
