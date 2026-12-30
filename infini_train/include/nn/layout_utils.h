#pragma once

#include <cstdint>
#include <memory>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

struct NCHWShape {
  int64_t n = 0;
  int64_t c = 0;
  int64_t h = 0;
  int64_t w = 0;
};

// Framework-level contiguity materialization for vision operators.
// Vision kernels assume contiguous NCHW storage; non-contiguous tensors are
// materialized once at the framework boundary.
std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &tensor);

// Validates that `tensor` is a 4D NCHW tensor with positive dimensions.
NCHWShape ValidateNCHW(const std::shared_ptr<Tensor> &tensor,
                       const char *op_name);

// Standard 2D convolution spatial output dimension with dilation.
int64_t ComputeConv2dOutputSize(int64_t input_size, int64_t kernel_size,
                                int64_t stride, int64_t padding,
                                int64_t dilation = 1);

// Standard 2D pooling spatial output dimension (floor mode).
int64_t ComputePool2dOutputSize(int64_t input_size, int64_t kernel_size,
                                int64_t stride, int64_t padding);

}  // namespace infini_train::nn
