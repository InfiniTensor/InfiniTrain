#include "infini_train/include/nn/modules/pooling.h"

#include <array>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/nn/vision_utils.h"

namespace infini_train::nn {

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : MaxPool2d(std::array<int64_t, 2>{kernel_size, kernel_size},
                std::array<int64_t, 2>{stride == -1 ? kernel_size : stride,
                                       stride == -1 ? kernel_size : stride},
                std::array<int64_t, 2>{padding, padding}) {}

MaxPool2d::MaxPool2d(std::array<int64_t, 2> kernel_size,
                     std::array<int64_t, 2> stride,
                     std::array<int64_t, 2> padding)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding) {
  ValidatePool2dParams(kernel_size_, stride_, padding_);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  auto input = EnsureContiguous4D(input_tensors[0], kType);
  auto outputs =
      std::make_shared<autograd::MaxPool2d>(kernel_size_, stride_, padding_)
          ->Apply({input});
  return {outputs[0]};
}

const std::array<int64_t, 2> &MaxPool2d::kernel_size() const {
  return kernel_size_;
}

const std::array<int64_t, 2> &MaxPool2d::stride() const { return stride_; }

const std::array<int64_t, 2> &MaxPool2d::padding() const { return padding_; }

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d(std::array<int64_t, 2>{output_size, output_size}) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
    : CloneableModule(kType), output_size_(output_size) {
  CHECK_GT(output_size_[0], 0)
      << "AdaptiveAvgPool2d: output_h must be positive";
  CHECK_GT(output_size_[1], 0)
      << "AdaptiveAvgPool2d: output_w must be positive";
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  auto input = EnsureContiguous4D(input_tensors[0], kType);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply({input});
}

const std::array<int64_t, 2> &AdaptiveAvgPool2d::output_size() const {
  return output_size_;
}

}  // namespace infini_train::nn
