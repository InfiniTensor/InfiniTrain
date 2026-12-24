#include "infini_train/include/nn/modules/pooling.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/pooling.h"

namespace infini_train::nn {
MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return std::make_shared<autograd::MaxPool2d>(kernel_size_, stride_, padding_)
      ->Apply(inputs);
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d(output_size, output_size) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_height,
                                     int64_t output_width)
    : CloneableModule(kType),
      output_height_(output_height),
      output_width_(output_width) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_height_,
                                                       output_width_)
      ->Apply(inputs);
}
}  // namespace infini_train::nn
