#include <algorithm>
#include <cmath>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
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

// When an embedding shares its weight with a dense projection, read the
// indexed gradient at the point of accumulation. A dense temporary and
// a synchronous materialization would otherwise last for a single add.
__global__ void AccumulateIndexedKernel(const int32_t *map, const float *values,
                                        float rate, float *dst, int64_t rows,
                                        int64_t width, int64_t count) {
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const int32_t slot = map[r];
    for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
      const float g =
          slot >= 0 && slot < count ? values[slot * width + j] : 0.0f;
      dst[r * width + j] += common::cuda::Mul(g, rate);
    }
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

  if (gradient->Dtype() == DataType::kFLOAT32 &&
      tensor->Dtype() == DataType::kFLOAT32 &&
      gradient->Dims() == tensor->Dims() && gradient->Dims().size() == 2 &&
      num_elements && gradient->GetDevice() == device) {
    const auto rows = gradient->IndexedRowsForRead();
    if (rows.first && rows.first->IsContiguous() &&
        rows.second->IsContiguous()) {
      const auto n = gradient->Dims()[0], width = gradient->Dims()[1];
      AccumulateIndexedKernel<<<std::min<int64_t>(n, 65535), 256, 0,
                                cuda_stream>>>(
          static_cast<const int32_t *>(rows.first->DataPtr()),
          static_cast<const float *>(rows.second->DataPtr()), rate,
          static_cast<float *>(tensor->DataPtr()), n, width,
          rows.second->Dims()[0]);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      gradient->Dtype(),
      [=]<typename T>() {
        AccumulateGradKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(gradient->DataPtr()), rate,
            static_cast<T *>(tensor->DataPtr()), num_elements);
      },
      "CUDA AccumulateGrad");
}

template <typename T, bool Indexed = false>
__global__ void AdamAccumulateGradKernel(
    const T *grad_data, T *param_data, size_t num_elements, T *m_data,
    T *v_data, float learning_rate, float beta1, float beta2, float eps,
    const float bias_correction_m, const float bias_correction_v,
    const int32_t *index = nullptr, size_t width = 0, int64_t count = 0) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    // Rows absent from this batch still need momentum decay and a step.
    T g;
    if constexpr (Indexed) {
      const auto slot = index[idx / width];
      g = slot >= 0 && slot < count ? grad_data[slot * width + idx % width]
                                    : 0.0f;
    } else {
      g = grad_data[idx];
    }
    m_data[idx] = common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                                    common::cuda::Cast<T>(1 - beta1) * g);
    v_data[idx] = common::cuda::Fma(common::cuda::Cast<T>(beta2), v_data[idx],
                                    common::cuda::Cast<T>(1 - beta2) * g * g);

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

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
      },
      "CUDA AdamAccumulateGrad");
}
void AdamAccumulateIndexedRows(const std::shared_ptr<Tensor> &index,
                               const std::shared_ptr<Tensor> &values,
                               const std::shared_ptr<Tensor> &param,
                               const std::shared_ptr<Tensor> &m,
                               const std::shared_ptr<Tensor> &v,
                               float learning_rate, float beta1, float beta2,
                               float eps, int64_t t) {
  const auto n = param->NumElements();
  if (!n) return;
  CHECK(param->Dtype() == DataType::kFLOAT32 && m->Dtype() == param->Dtype() &&
        v->Dtype() == param->Dtype());
  CHECK(param->Dims().size() == 2 && param->Dims()[0] == index->Dims()[0] &&
        param->Dims()[1] == values->Dims()[1]);
  const auto dev = param->GetDevice();
  const auto map = index->Contiguous(), data = values->Contiguous();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  AdamAccumulateGradKernel<float, true><<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const float *>(data->DataPtr()),
      static_cast<float *>(param->DataPtr()), n,
      static_cast<float *>(m->DataPtr()), static_cast<float *>(v->DataPtr()),
      learning_rate, beta1, beta2, eps, 1.0f - std::pow(beta1, t),
      1.0f - std::pow(beta2, t), static_cast<const int32_t *>(map->DataPtr()),
      param->Dims()[1], values->Dims()[0]);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateIndexedRows)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
