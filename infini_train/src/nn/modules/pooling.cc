#include "infini_train/include/nn/modules/pooling.h"

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/tensor.h"
namespace infini_train::nn {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel)
    : MaxPool2d(kernel, kernel, {0, 0}) {}
MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride)
    : MaxPool2d(kernel, stride, {0, 0}) {}
MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding)
    : CloneableModule("MaxPool2d"),
      kernel_(kernel),
      stride_(stride),
      padding_(padding) {}
Tensors MaxPool2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return std::make_shared<autograd::MaxPool2d>(kernel_, stride_, padding_)
      ->Apply(inputs);
}
AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : CloneableModule("AdaptiveAvgPool2d"), output_size_(output_size) {}
Tensors AdaptiveAvgPool2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply(inputs);
}
}  // namespace infini_train::nn
