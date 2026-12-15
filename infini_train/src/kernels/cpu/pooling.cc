#include "infini_train/src/kernels/common/pooling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> kernel_size,
    std::array<int64_t, 2> stride, std::array<int64_t, 2> padding) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  ValidatePoolTensor(input);
  const Pool2dGeometry shape(input->Dims(), kernel_size, stride, padding);
  auto output =
      std::make_shared<Tensor>(shape.OutputDims(), DataType::kFLOAT32);
  auto indices = std::make_shared<Tensor>(shape.OutputDims(), DataType::kINT64);
  const auto *source = static_cast<const float *>(input->DataPtr());
  auto *destination = static_cast<float *>(output->DataPtr());
  auto *positions = static_cast<int64_t *>(indices->DataPtr());
  for (int64_t index = 0; index < output->NumElements(); ++index) {
    const int64_t plane = index / (shape.output_h * shape.output_w);
    const int64_t hstart =
        index / shape.output_w % shape.output_h * shape.stride_h - shape.pad_h;
    const int64_t wstart =
        index % shape.output_w * shape.stride_w - shape.pad_w;
    float maximum = -std::numeric_limits<float>::infinity();
    int64_t selected = -1;
    for (int64_t h = std::max<int64_t>(hstart, 0);
         h < std::min(hstart + shape.kernel_h, shape.height); ++h) {
      for (int64_t w = std::max<int64_t>(wstart, 0);
           w < std::min(wstart + shape.kernel_w, shape.width); ++w) {
        const int64_t offset = (plane * shape.height + h) * shape.width + w;
        const float value = source[offset];
        if (selected < 0 || value > maximum || std::isnan(value)) {
          maximum = value;
          selected = offset;
        }
      }
    }
    destination[index] = maximum;
    positions[index] = selected;
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &gradient,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  CHECK(gradient->Dtype() == DataType::kFLOAT32);
  ValidatePoolGradient(gradient, indices);
  auto result = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  result->Fill(0.0f);
  const auto *source = static_cast<const float *>(gradient->DataPtr());
  const auto *positions = static_cast<const int64_t *>(indices->DataPtr());
  auto *destination = static_cast<float *>(result->DataPtr());
  for (int64_t index = 0; index < gradient->NumElements(); ++index) {
    destination[positions[index]] += source[index];
  }
  return result;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> output_size) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  ValidatePoolTensor(input);
  const Pool2dGeometry shape(input->Dims(), output_size);
  auto output =
      std::make_shared<Tensor>(shape.OutputDims(), DataType::kFLOAT32);
  const auto *source = static_cast<const float *>(input->DataPtr());
  auto *destination = static_cast<float *>(output->DataPtr());
  for (int64_t index = 0; index < output->NumElements(); ++index) {
    const int64_t plane = index / (shape.output_h * shape.output_w);
    const int64_t oh = index / shape.output_w % shape.output_h;
    const int64_t ow = index % shape.output_w;
    const int64_t hstart = oh * shape.height / shape.output_h;
    const int64_t hend =
        ((oh + 1) * shape.height + shape.output_h - 1) / shape.output_h;
    const int64_t wstart = ow * shape.width / shape.output_w;
    const int64_t wend =
        ((ow + 1) * shape.width + shape.output_w - 1) / shape.output_w;
    float sum = 0.0f;
    for (int64_t h = hstart; h < hend; ++h) {
      for (int64_t w = wstart; w < wend; ++w) {
        sum += source[(plane * shape.height + h) * shape.width + w];
      }
    }
    destination[index] =
        sum / static_cast<float>((hend - hstart) * (wend - wstart));
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &gradient,
    const std::vector<int64_t> &input_dims) {
  CHECK(gradient->Dtype() == DataType::kFLOAT32);
  ValidatePoolTensor(gradient);
  const Pool2dGeometry shape(input_dims,
                             {gradient->Dims()[2], gradient->Dims()[3]});
  auto result = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  result->Fill(0.0f);
  const auto *source = static_cast<const float *>(gradient->DataPtr());
  auto *destination = static_cast<float *>(result->DataPtr());
  for (int64_t index = 0; index < gradient->NumElements(); ++index) {
    const int64_t plane = index / (shape.output_h * shape.output_w);
    const int64_t oh = index / shape.output_w % shape.output_h;
    const int64_t ow = index % shape.output_w;
    const int64_t hstart = oh * shape.height / shape.output_h;
    const int64_t hend =
        ((oh + 1) * shape.height + shape.output_h - 1) / shape.output_h;
    const int64_t wstart = ow * shape.width / shape.output_w;
    const int64_t wend =
        ((ow + 1) * shape.width + shape.output_w - 1) / shape.output_w;
    const float value =
        source[index] / static_cast<float>((hend - hstart) * (wend - wstart));
    for (int64_t h = hstart; h < hend; ++h) {
      for (int64_t w = wstart; w < wend; ++w) {
        destination[(plane * shape.height + h) * shape.width + w] += value;
      }
    }
  }
  return result;
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dForward,
                infini_train::kernels::cpu::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dBackward,
                infini_train::kernels::cpu::MaxPool2dBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU,
                AdaptiveAvgPool2dForward,
                infini_train::kernels::cpu::AdaptiveAvgPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU,
                AdaptiveAvgPool2dBackward,
                infini_train::kernels::cpu::AdaptiveAvgPool2dBackward)
