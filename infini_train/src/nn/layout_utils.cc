#include "infini_train/include/nn/layout_utils.h"

#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::nn {

std::shared_ptr<Tensor> EnsureContiguous(
    const std::shared_ptr<Tensor> &tensor) {
  CHECK(tensor != nullptr) << "EnsureContiguous: tensor must not be null";
  return tensor->IsContiguous() ? tensor : tensor->Contiguous();
}

NCHWShape ValidateNCHW(const std::shared_ptr<Tensor> &tensor,
                       const char *op_name) {
  CHECK(tensor != nullptr) << op_name << ": input tensor must not be null";
  const auto &dims = tensor->Dims();
  CHECK_EQ(dims.size(), 4U)
      << op_name << " expects 4D NCHW input, got ndim=" << dims.size();
  CHECK_GT(dims[0], 0) << op_name << ": batch size N must be > 0";
  CHECK_GT(dims[1], 0) << op_name << ": channel count C must be > 0";
  CHECK_GT(dims[2], 0) << op_name << ": height H must be > 0";
  CHECK_GT(dims[3], 0) << op_name << ": width W must be > 0";
  return NCHWShape{.n = dims[0], .c = dims[1], .h = dims[2], .w = dims[3]};
}

int64_t ComputeConv2dOutputSize(int64_t input_size, int64_t kernel_size,
                                int64_t stride, int64_t padding,
                                int64_t dilation) {
  CHECK_GT(kernel_size, 0) << "Conv2d kernel_size must be > 0";
  CHECK_GT(stride, 0) << "Conv2d stride must be > 0";
  CHECK_GE(padding, 0) << "Conv2d padding must be >= 0";
  CHECK_GT(dilation, 0) << "Conv2d dilation must be > 0";
  const int64_t effective_k = dilation * (kernel_size - 1) + 1;
  const int64_t numer = input_size + 2 * padding - effective_k;
  CHECK_GE(numer, 0) << "Conv2d output spatial size would be <= 0 (input="
                     << input_size << ", kernel=" << kernel_size
                     << ", padding=" << padding << ", dilation=" << dilation
                     << ")";
  return numer / stride + 1;
}

int64_t ComputePool2dOutputSize(int64_t input_size, int64_t kernel_size,
                                int64_t stride, int64_t padding) {
  CHECK_GT(kernel_size, 0) << "Pool2d kernel_size must be > 0";
  CHECK_GT(stride, 0) << "Pool2d stride must be > 0";
  CHECK_GE(padding, 0) << "Pool2d padding must be >= 0";
  CHECK_LE(padding * 2, kernel_size)
      << "Pool2d padding should be at most half of kernel_size";
  const int64_t numer = input_size + 2 * padding - kernel_size;
  CHECK_GE(numer, 0) << "Pool2d output spatial size would be <= 0";
  return numer / stride + 1;
}

}  // namespace infini_train::nn
