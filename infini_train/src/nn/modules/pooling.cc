#include "infini_train/include/nn/modules/pooling.h"

#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/nn/vision_utils.h"

namespace infini_train::nn {

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule(kType),
      kernel_h_(kernel_size),
      kernel_w_(kernel_size),
      stride_h_(stride < 0 ? kernel_size : stride),
      stride_w_(stride < 0 ? kernel_size : stride),
      padding_h_(padding),
      padding_w_(padding) {
  CHECK_GT(kernel_h_, 0);
  CHECK_GT(stride_h_, 0);
  CHECK_GE(padding_h_, 0);
}

MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding)
    : CloneableModule(kType),
      kernel_h_(kernel_size.first),
      kernel_w_(kernel_size.second),
      stride_h_(stride.first),
      stride_w_(stride.second),
      padding_h_(padding.first),
      padding_w_(padding.second) {
  CHECK_GT(kernel_h_, 0);
  CHECK_GT(kernel_w_, 0);
  CHECK_GT(stride_h_, 0);
  CHECK_GT(stride_w_, 0);
  CHECK_GE(padding_h_, 0);
  CHECK_GE(padding_w_, 0);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U) << "MaxPool2d expects exactly 1 input";
  auto outputs =
      std::make_shared<autograd::MaxPool2d>(kernel_h_, kernel_w_, stride_h_,
                                            stride_w_, padding_h_, padding_w_)
          ->Apply(input_tensors);
  return {outputs[0]};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d(output_size, output_size) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
    : CloneableModule(kType), output_h_(output_h), output_w_(output_w) {
  vision::ValidateAdaptivePool2dOutputSize(output_h_, output_w_);
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : AdaptiveAvgPool2d(output_size.first, output_size.second) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U)
      << "AdaptiveAvgPool2d expects exactly 1 input";
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_h_, output_w_)
      ->Apply(input_tensors);
}

}  // namespace infini_train::nn
