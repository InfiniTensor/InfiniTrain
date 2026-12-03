#include <stdint.h>

#include <memory>
#include <tuple>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
// Contract (identical to torch.nn.BatchNorm2d):
//   input        [N, C, H, W]
//   weight       [C] or nullptr (affine = false)
//   bias         [C] or nullptr
//   running_mean [C] or nullptr (track_running_stats = false)
//   running_var  [C] or nullptr
// Output: {output [N, C, H, W], save_mean [C], save_invstd [C]}
//
// While training, the kernel normalizes with the current batch statistics,
// writes the updated running statistics back into running_mean / running_var
// in place, and returns the statistics used for the forward pass so that the
// backward pass does not recompute them. While evaluating, it reads the running
// statistics and leaves them untouched.
//
// Statistical detail to get right: normalization uses the biased variance
// (divide by N), while the running variance update uses the unbiased variance
// (divide by N - 1), exactly like PyTorch.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  LOG(FATAL) << "BatchNorm2dForward: CUDA kernel is not implemented yet";
  return {};
}

// Returns {grad_input, grad_weight, grad_bias}; grad_weight / grad_bias are
// nullptr when affine is disabled.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &bias,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training,
                    float eps) {
  LOG(FATAL) << "BatchNorm2dBackward: CUDA kernel is not implemented yet";
  return {};
}

__global__ void IncrementNumBatchesTrackedKernel(int64_t *value) {
  *value += 1;
}

// num_batches_tracked is an integer scalar buffer updated once per training
// forward; it has no gradient, so it is a plain kernel rather than a Function.
void IncrementNumBatchesTracked(
    const std::shared_ptr<Tensor> &num_batches_tracked) {
  CHECK(num_batches_tracked != nullptr)
      << "IncrementNumBatchesTracked: buffer must not be null";
  CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
      << "IncrementNumBatchesTracked: buffer must be int64";
  CHECK_EQ(num_batches_tracked->NumElements(), 1)
      << "IncrementNumBatchesTracked: buffer must hold exactly one value";

  auto device = num_batches_tracked->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  IncrementNumBatchesTrackedKernel<<<1, 1, 0, cuda_stream>>>(
      static_cast<int64_t *>(num_batches_tracked->DataPtr()));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(IncrementNumBatchesTracked)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
