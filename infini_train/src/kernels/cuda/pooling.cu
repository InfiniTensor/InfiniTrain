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

#include "infini_train/src/kernels/cuda/vision_common.cuh"

namespace infini_train::kernels::cuda {
namespace {
using Spatial = std::pair<int64_t, int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

void CheckTensor(const TensorPtr &tensor) {
  CHECK(tensor);
  CHECK(tensor->GetDevice().type() == Device::DeviceType::kCUDA);
  CHECK(tensor->Dtype() == DataType::kFLOAT32 && tensor->IsContiguous());
  CHECK_EQ(tensor->Dims().size(), 4);
  for (auto dim : tensor->Dims()) CHECK_GT(dim, 0);
}

struct Axis {
  int64_t input, output, kernel, stride, padding;
  __device__ void Window(int64_t i, int64_t &start, int64_t &end) const {
    if (kernel == 0) {
      start = i * input / output;
      end = ((i + 1) * input - 1) / output + 1;
      return;
    }
    const int64_t begin = i * stride - padding;
    start = begin > 0 ? begin : 0;
    end = begin + kernel < input ? begin + kernel : input;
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

__device__ float ReadWindow(const float *x, Axis height, Axis width,
                            int64_t base, int64_t row, int64_t col,
                            int64_t &best) {
  int64_t top, bottom, left, right;
  height.Window(row, top, bottom);
  width.Window(col, left, right);
  best = base + top * width.input + left;
  float sum = 0;
  for (auto y = top; y < bottom; ++y)
    for (auto j = left; j < right; ++j) {
      const auto i = base + y * width.input + j;
      if (height.kernel) {
        if (x[i] > x[best] || isnan(x[i])) best = i;
      } else {
        sum += x[i];
      }
    }
  return height.kernel
             ? x[best]
             : sum / static_cast<float>((bottom - top) * (right - left));
}

__global__ void PoolForward(const float *x, float *y, Axis height, Axis width,
                            int64_t count) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto row = i / width.output % height.output;
  const auto col = i % width.output;
  const auto base =
      i / (width.output * height.output) * height.input * width.input;
  int64_t best;
  y[i] = ReadWindow(x, height, width, base, row, col, best);
}

// Independent planes prevent write races for overlapping windows. Preserve
// accumulation order within a plane, including non-divisible average pools.
__global__ void PoolBackward(const float *x, const float *dy, float *dx,
                             Axis height, Axis width, int64_t planes) {
  const int64_t plane = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (plane >= planes) return;
  const auto size = height.input * width.input, base = plane * size;
  const auto result_base = plane * height.output * width.output;
  for (int64_t i = 0; i < size; ++i) dx[base + i] = 0;
  for (int64_t row = 0; row < height.output; ++row)
    for (int64_t col = 0; col < width.output; ++col) {
      const auto delta = dy[result_base + row * width.output + col];
      if (height.kernel) {
        int64_t best;
        ReadWindow(x, height, width, base, row, col, best);
        dx[best] += delta;
      } else {
        int64_t top, bottom, left, right;
        height.Window(row, top, bottom);
        width.Window(col, left, right);
        const float step =
            delta / static_cast<float>((bottom - top) * (right - left));
        for (auto y = top; y < bottom; ++y)
          for (auto j = left; j < right; ++j)
            dx[base + y * width.input + j] += step;
      }
    }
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
  const auto device = input->GetDevice();
  vision::Check(input, device, 4);
  if (gradient) vision::Check(gradient, device, 4);
  core::DeviceGuard guard(device);
  auto result = std::make_shared<Tensor>(gradient ? dims : shape,
                                         DataType::kFLOAT32, device);
  const auto planes = dims[0] * dims[1];
  if (!gradient) {
    const auto count = planes * spatial;
    PoolForward<<<vision::Blocks(count), vision::kThreads, 0,
                  vision::Stream(device)>>>(
        vision::Data(input), vision::Data(result), height, width, count);
  } else {
    PoolBackward<<<vision::Blocks(planes), vision::kThreads, 0,
                   vision::Stream(device)>>>(
        vision::Data(input), vision::Data(gradient), vision::Data(result),
        height, width, planes);
  }
  vision::CheckLaunch();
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
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dForward,
                infini_train::kernels::cuda::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dBackward,
                infini_train::kernels::cuda::MaxPool2dBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                AdaptiveAvgPool2dForward,
                infini_train::kernels::cuda::AdaptiveAvgPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                AdaptiveAvgPool2dBackward,
                infini_train::kernels::cuda::AdaptiveAvgPool2dBackward)
