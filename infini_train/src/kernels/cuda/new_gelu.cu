#include <cstddef>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

// Match the composed NewGELU operations: the half-input product rounds in
// the source dtype, while Pow, Tanh and the resulting product use FP32.
// Keep the exponent a kernel parameter, as in the standalone Pow kernels.
template <typename T, bool Backward>
__global__ void NewGELUKernel(const T *input, const float *grad, float *output,
                              size_t count, float exponent) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  constexpr float kScale = 0.7978845608028654f;
  constexpr float kCubic = 0.044715f;
  const T val = input[i];
  const float x = common::cuda::Cast<float>(val);
  const float half_x = common::cuda::Cast<float>(
      common::cuda::Mul(val, common::cuda::Cast<T>(0.5f)));
  const float cubic = __fmul_rn(kCubic, powf(x, exponent));
  const float y = tanhf(kScale * __fadd_rn(x, cubic));
  if constexpr (Backward) {
    const float g = grad[i];
    const float d = __fmul_rn(__fmul_rn(g, half_x), 1.0f - y * y) * kScale;
    const float direct = __fmul_rn(g, 1.0f + y) * 0.5f;
    const float power = __fmul_rn(exponent, powf(x, exponent - 1.0f));
    output[i] = __fadd_rn(__fadd_rn(direct, d), __fmul_rn(d * kCubic, power));
  } else {
    output[i] = half_x * (1.0f + y);
  }
}

template <bool Backward>
std::shared_ptr<Tensor> RunNewGELU(const std::shared_ptr<Tensor> &input,
                                   const std::shared_ptr<Tensor> &grad) {
  CHECK(input->IsContiguous());
  CHECK(!grad || grad->IsContiguous());
  const auto device = input->GetDevice();
  const auto count = input->NumElements();
  auto result =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  if (count == 0) {
    return result;
  }
  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();
  constexpr int kThreads = 256;
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      input->Dtype(),
      [=]<typename T>() {
        NewGELUKernel<T, Backward>
            <<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()),
                grad ? static_cast<const float *>(grad->DataPtr()) : nullptr,
                static_cast<float *>(result->DataPtr()), count, 3.0f);
      },
      "CUDA NewGELU");
  return result;
}

}  // namespace

std::shared_ptr<Tensor> NewGELUForward(const std::shared_ptr<Tensor> &input) {
  return RunNewGELU<false>(input, nullptr);
}

std::shared_ptr<Tensor> NewGELUBackward(const std::shared_ptr<Tensor> &input,
                                        const std::shared_ptr<Tensor> &grad) {
  CHECK(input->Dims() == grad->Dims());
  const auto upstream =
      grad->Dtype() == DataType::kFLOAT32
          ? grad
          : std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  return RunNewGELU<true>(input, upstream);
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, NewGELUForward,
                infini_train::kernels::cuda::NewGELUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, NewGELUBackward,
                infini_train::kernels::cuda::NewGELUBackward)
