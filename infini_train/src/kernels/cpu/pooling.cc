#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Spatial = std::pair<int64_t, int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

void CheckTensor(const TensorPtr &tensor) {
  DCHECK(tensor != nullptr);
  DCHECK(tensor->GetDevice().type() == Device::DeviceType::kCPU);
  DCHECK(tensor->IsContiguous());
  DCHECK_EQ(tensor->Dims().size(), 4);
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  for (auto dim : tensor->Dims()) CHECK_GT(dim, 0);
}

struct Axis {
  int64_t input, output, kernel, stride, padding;
  Spatial Window(int64_t i) const {
    if (kernel == 0)
      return {i * input / output, ((i + 1) * input - 1) / output + 1};
    const int64_t begin = i * stride - padding;
    return {std::max<int64_t>(0, begin), std::min(input, begin + kernel)};
  }
};

Axis MaxAxis(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
  CHECK_GT(kernel, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_LE(padding, kernel / 2);
  CHECK_LE(padding, (std::numeric_limits<int64_t>::max() - input) / 2);
  CHECK_GE(input + 2 * padding, kernel);
  return {input, (input + 2 * padding - kernel) / stride + 1, kernel, stride,
          padding};
}
Axis AvgAxis(int64_t input, int64_t output) {
  CHECK_GT(output, 0);
  CHECK_LE(output, std::numeric_limits<int64_t>::max() / input);
  return {input, output, 0, 0, 0};
}

TensorPtr Pool(const TensorPtr &input, const TensorPtr &gradient, Axis height,
               Axis width) {
  const auto &dims = input->Dims();
  CHECK_LE(height.output, std::numeric_limits<int64_t>::max() / width.output);
  const auto spatial = height.output * width.output;
  // Tensor currently computes its element count with an int accumulator.
  const auto max_elements = std::numeric_limits<int>::max();
  CHECK_LE(dims[0], max_elements / spatial / dims[1]);
  const std::vector<int64_t> shape{dims[0], dims[1], height.output,
                                   width.output};
  if (gradient) {
    CheckTensor(gradient);
    CHECK(gradient->Dims() == shape);
  }
  auto result = std::make_shared<Tensor>(
      gradient ? dims : shape, DataType::kFLOAT32, input->GetDevice());
  auto *values = static_cast<float *>(result->DataPtr());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *dy =
      gradient ? static_cast<const float *>(gradient->DataPtr()) : nullptr;
  if (dy) std::fill_n(values, result->NumElements(), 0.0f);
  for (int64_t plane = 0; plane < dims[0] * dims[1]; ++plane) {
    const auto base = plane * height.input * width.input;
    for (int64_t row = 0; row < height.output; ++row) {
      const auto [top, bottom] = height.Window(row);
      for (int64_t col = 0; col < width.output; ++col) {
        const auto [left, right] = width.Window(col);
        const auto index = plane * spatial + row * width.output + col;
        auto best = base + top * width.input + left;
        float sum = 0;
        const auto area = static_cast<float>((bottom - top) * (right - left));
        for (auto y = top; y < bottom; ++y)
          for (auto j = left; j < right; ++j) {
            const auto i = base + y * width.input + j;
            if (height.kernel) {
              if (x[i] > x[best] || std::isnan(x[i])) best = i;
            } else if (dy)
              values[i] += dy[index] / area;
            else
              sum += x[i];
          }
        if (!dy)
          values[index] = height.kernel ? x[best] : sum / area;
        else if (height.kernel)
          values[best] += dy[index];
      }
    }
  }
  return result;
}
TensorPtr MaxPool(const TensorPtr &x, const TensorPtr &dy, Spatial kernel,
                  Spatial stride, Spatial pad) {
  CheckTensor(x);
  return Pool(x, dy,
              MaxAxis(x->Dims()[2], kernel.first, stride.first, pad.first),
              MaxAxis(x->Dims()[3], kernel.second, stride.second, pad.second));
}
TensorPtr AvgPool(const TensorPtr &x, const TensorPtr &dy, Spatial out) {
  CheckTensor(x);
  return Pool(x, dy, AvgAxis(x->Dims()[2], out.first),
              AvgAxis(x->Dims()[3], out.second));
}
}  // namespace
TensorPtr MaxPool2dForward(TensorPtr x, Spatial k, Spatial s, Spatial p) {
  return MaxPool(x, nullptr, k, s, p);
}
TensorPtr MaxPool2dBackward(TensorPtr x, TensorPtr dy, Spatial k, Spatial s,
                            Spatial p) {
  return MaxPool(x, dy, k, s, p);
}
TensorPtr AdaptiveAvgPool2dForward(TensorPtr x, Spatial out) {
  return AvgPool(x, nullptr, out);
}
TensorPtr AdaptiveAvgPool2dBackward(TensorPtr x, TensorPtr dy, Spatial out) {
  return AvgPool(x, dy, out);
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
