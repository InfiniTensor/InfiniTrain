#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
// Contract (shared by every backend, identical to torch.nn.Conv2d):
//   input  [N, in_channels, H, W]
//   weight [out_channels, in_channels / groups, kh, kw]
//   bias   [out_channels] or nullptr
//   output [N, out_channels, H_out, W_out]
//   H_out = (H + 2 * padding_h - kh) / stride_h + 1
//
// Implementation is intentionally left open: a direct loop nest, im2col +
// GEMM, a Winograd transform or a vendor library are all valid. Whatever is
// chosen must not leak buffers into the public interface.
std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      const std::vector<int64_t> &stride,
                                      const std::vector<int64_t> &padding,
                                      int64_t groups) {
  LOG(FATAL) << "Conv2dForward: CUDA kernel is not implemented yet";
  return nullptr;
}

// grad_input has the same shape as input.
std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
    int64_t groups) {
  LOG(FATAL) << "Conv2dBackwardInput: CUDA kernel is not implemented yet";
  return nullptr;
}

// grad_weight has the same shape as weight, accumulated over the batch.
std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
    int64_t groups) {
  LOG(FATAL) << "Conv2dBackwardWeight: CUDA kernel is not implemented yet";
  return nullptr;
}

// grad_bias[out_channels] = sum over (N, H_out, W_out) of grad_output.
std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  LOG(FATAL) << "Conv2dBackwardBias: CUDA kernel is not implemented yet";
  return nullptr;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV_KERNEL