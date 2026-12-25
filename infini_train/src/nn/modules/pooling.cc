#include "infini_train/include/nn/modules/pooling.h"

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"

namespace infini_train::nn {
MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding,
                     int64_t dilation, bool ceil_mode)
    : MaxPool2d({kernel_size, kernel_size}, {stride, stride},
                {padding, padding}, {dilation, dilation}, ceil_mode) {}

MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding,
                     std::pair<int64_t, int64_t> dilation, bool ceil_mode)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_((stride.first < 0 || stride.second < 0) ? kernel_size : stride),
      padding_(padding),
      dilation_(dilation),
      ceil_mode_(ceil_mode) {
  CHECK_GT(kernel_size_.first, 0);
  CHECK_GT(kernel_size_.second, 0);
  CHECK_GT(stride_.first, 0);
  CHECK_GT(stride_.second, 0);
  CHECK_GE(padding_.first, 0);
  CHECK_GE(padding_.second, 0);
  CHECK_GT(dilation_.first, 0);
  CHECK_GT(dilation_.second, 0);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto outputs = std::make_shared<autograd::MaxPool2d>(
                     kernel_size_, stride_, padding_, dilation_, ceil_mode_)
                     ->Apply(input_tensors);
  return {outputs[0]};
}

AvgPool2d::AvgPool2d(int64_t kernel_size, int64_t stride, int64_t padding,
                     bool ceil_mode, bool count_include_pad)
    : AvgPool2d({kernel_size, kernel_size}, {stride, stride},
                {padding, padding}, ceil_mode, count_include_pad) {}

AvgPool2d::AvgPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding, bool ceil_mode,
                     bool count_include_pad)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_((stride.first < 0 || stride.second < 0) ? kernel_size : stride),
      padding_(padding),
      ceil_mode_(ceil_mode),
      count_include_pad_(count_include_pad) {
  CHECK_GT(kernel_size_.first, 0);
  CHECK_GT(kernel_size_.second, 0);
  CHECK_GT(stride_.first, 0);
  CHECK_GT(stride_.second, 0);
  CHECK_GE(padding_.first, 0);
  CHECK_GE(padding_.second, 0);
}

std::vector<std::shared_ptr<Tensor>> AvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::AvgPool2d>(kernel_size_, stride_, padding_,
                                               ceil_mode_, count_include_pad_)
      ->Apply(input_tensors);
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d({output_size, output_size}) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : CloneableModule(kType), output_size_(output_size) {
  CHECK_GT(output_size_.first, 0);
  CHECK_GT(output_size_.second, 0);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply(input_tensors);
}
}  // namespace infini_train::nn
