// CPU kernel for Flatten: (N, C, H, W) -> (N, C*H*W).
//
// Forward:  flatten input from dim 1 onward using Tensor::Flatten(1, -1)
// Backward: reshape grad_output back to input_dims (data is the same,
//           just a different view — CopyFrom preserves values)
//
// FP32, contiguous tensors. Same registration pattern as conv2d_cpu_kernel.cc.

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> FlattenForward(const std::shared_ptr<Tensor> &input) {
  // Tensor::Flatten(start=1, end=-1) flattens dims [1, last] into one.
  // (N, C, H, W) -> (N, C*H*W)
  return input->Flatten(1, -1);
}

std::shared_ptr<Tensor> FlattenBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  // Reshape grad_output back to the original input shape.
  // The underlying data is identical; only the shape changes.
  auto result = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  const int64_t n = grad_output->NumElements();
  CHECK_EQ(result->NumElements(), n);
  const float *src = static_cast<const float *>(grad_output->DataPtr());
  float *dst = static_cast<float *>(result->DataPtr());
  std::memcpy(dst, src, sizeof(float) * n);
  return result;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_FLATTEN_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_FLATTEN_KERNEL(FlattenForward)
REGISTER_CPU_FLATTEN_KERNEL(FlattenBackward)

#undef REGISTER_CPU_FLATTEN_KERNEL
