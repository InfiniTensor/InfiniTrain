#include "infini_train/include/nn/modules/pooling.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"

namespace infini_train::nn {

MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::optional<std::pair<int64_t, int64_t>> stride,
                     std::pair<int64_t, int64_t> padding,
                     std::pair<int64_t, int64_t> dilation, bool ceil_mode)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_(stride.value_or(kernel_size)),
      padding_(padding),
      dilation_(dilation),
      ceil_mode_(ceil_mode) {
  CHECK_GT(kernel_size_.first, 0) << "MaxPool2d: kernel_h must be > 0";
  CHECK_GT(kernel_size_.second, 0) << "MaxPool2d: kernel_w must be > 0";
  CHECK_GT(stride_.first, 0) << "MaxPool2d: stride_h must be > 0";
  CHECK_GT(stride_.second, 0) << "MaxPool2d: stride_w must be > 0";
  CHECK_GE(padding_.first, 0) << "MaxPool2d: pad_h must be >= 0";
  CHECK_GE(padding_.second, 0) << "MaxPool2d: pad_w must be >= 0";
  CHECK_EQ(dilation_.first, 1) << "MaxPool2d: only dilation=1 is supported";
  CHECK_EQ(dilation_.second, 1) << "MaxPool2d: only dilation=1 is supported";
}

MaxPool2d::MaxPool2d(int64_t kernel_size, std::optional<int64_t> stride,
                     int64_t padding, int64_t dilation, bool ceil_mode)
    : MaxPool2d(std::pair<int64_t, int64_t>{kernel_size, kernel_size},
                stride.has_value() ? std::optional<std::pair<int64_t, int64_t>>(
                                         std::pair<int64_t, int64_t>{
                                             stride.value(), stride.value()})
                                   : std::nullopt,
                {padding, padding}, {dilation, dilation}, ceil_mode) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "MaxPool2d::Forward expects exactly 1 input tensor";
  Pool2dParams params{
      .kernel_h = kernel_size_.first,
      .kernel_w = kernel_size_.second,
      .stride_h = stride_.first,
      .stride_w = stride_.second,
      .pad_h = padding_.first,
      .pad_w = padding_.second,
      .dilation_h = dilation_.first,
      .dilation_w = dilation_.second,
      .ceil_mode = ceil_mode_,
  };
  auto outputs =
      std::make_shared<autograd::MaxPool2d>(params)->Apply({input_tensors[0]});
  return {outputs[0]};
}

std::pair<int64_t, int64_t> MaxPool2d::kernel_size() const {
  return kernel_size_;
}

std::pair<int64_t, int64_t> MaxPool2d::stride() const { return stride_; }

std::pair<int64_t, int64_t> MaxPool2d::padding() const { return padding_; }

std::pair<int64_t, int64_t> MaxPool2d::dilation() const { return dilation_; }

bool MaxPool2d::ceil_mode() const { return ceil_mode_; }

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : CloneableModule(kType), output_size_(output_size) {
  CHECK_GT(output_size_.first, 0) << "AdaptiveAvgPool2d: output_h must be > 0";
  CHECK_GT(output_size_.second, 0) << "AdaptiveAvgPool2d: output_w must be > 0";
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d(std::pair<int64_t, int64_t>{output_size, output_size}) {
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
    : AdaptiveAvgPool2d(std::pair<int64_t, int64_t>{output_h, output_w}) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "AdaptiveAvgPool2d::Forward expects exactly 1 input tensor";
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_.first,
                                                       output_size_.second)
      ->Apply({input_tensors[0]});
}

std::pair<int64_t, int64_t> AdaptiveAvgPool2d::output_size() const {
  return output_size_;
}

}  // namespace infini_train::nn
