// CUDA kernel for Flatten: (N, C, H, W) -> (N, C*H*W).
// Forward: reshape via Tensor::Flatten (no data copy, just metadata change).
// Backward: reshape grad_output back to input_dims.
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

static cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

std::shared_ptr<Tensor> FlattenForward(const std::shared_ptr<Tensor> &input) {
  // Flatten dims [1, last] into one: (N, C, H, W) -> (N, C*H*W)
  // This is a metadata-only operation, no data movement needed.
  return input->Flatten(1, -1);
}

std::shared_ptr<Tensor> FlattenBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  // Reshape grad_output back to original input shape.
  // Need to copy data because we create a new tensor.
  auto result = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                          grad_output->GetDevice());
  int64_t n = grad_output->NumElements();
  auto stream = GetStream(grad_output->GetDevice());
  CUDA_CHECK(cudaMemcpyAsync(result->DataPtr(), grad_output->DataPtr(),
                              n * sizeof(float), cudaMemcpyDeviceToDevice,
                              stream));
  return result;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FLATTEN_KERNEL(kernel_name)                      \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FLATTEN_KERNEL(FlattenForward)
REGISTER_CUDA_FLATTEN_KERNEL(FlattenBackward)

#undef REGISTER_CUDA_FLATTEN_KERNEL
