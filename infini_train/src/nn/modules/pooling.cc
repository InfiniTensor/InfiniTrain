#include "infini_train/include/nn/modules/pooling.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"

namespace infini_train::nn {
MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : MaxPool2d({kernel_size, kernel_size},
                std::array<int64_t, 2>{stride == 0 ? kernel_size : stride,
                                       stride == 0 ? kernel_size : stride},
                {padding, padding}) {}

MaxPool2d::MaxPool2d(std::array<int64_t, 2> kernel_size,
                     std::optional<std::array<int64_t, 2>> stride,
                     std::array<int64_t, 2> padding)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_(stride.value_or(kernel_size)),
      padding_(padding) {
  for (int axis = 0; axis < 2; ++axis) {
    CHECK_GT(kernel_size_[axis], 0);
    CHECK_GT(stride_[axis], 0);
    CHECK_GE(padding_[axis], 0);
    CHECK_LE(padding_[axis], kernel_size_[axis] / 2);
  }
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return {std::make_shared<autograd::MaxPool2d>(kernel_size_, stride_, padding_)
              ->Apply(inputs)[0]};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d(std::array<int64_t, 2>{output_size, output_size}) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
    : CloneableModule(kType), output_size_(output_size) {
  CHECK_GT(output_size[0], 0);
  CHECK_GT(output_size[1], 0);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply(inputs);
}
}  // namespace infini_train::nn
