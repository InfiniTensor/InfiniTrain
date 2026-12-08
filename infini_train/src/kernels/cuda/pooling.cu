#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using Spatial = std::pair<int64_t, int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

cudaStream_t GetCudaStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

void CheckTensor(const TensorPtr &tensor) {
  DCHECK(tensor != nullptr);
  DCHECK(tensor->GetDevice().IsCUDA());
  DCHECK(tensor->IsContiguous());
  DCHECK_EQ(tensor->Dims().size(), 4);
  for (int64_t dim : tensor->Dims()) {
    CHECK_GT(dim, 0);
  }
}

struct Axis {
  int64_t input;
  int64_t output;
  int64_t kernel;
  int64_t stride;
  int64_t padding;

  __device__ __forceinline__ void Window(int64_t i, int64_t &start,
                                         int64_t &end) const {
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

Axis MakeMaxAxis(int64_t input, int64_t kernel, int64_t stride,
                 int64_t padding) {
  CHECK_GT(kernel, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_LE(padding, kernel / 2);
  CHECK_LE(padding, (std::numeric_limits<int64_t>::max() - input) / 2);
  CHECK_GE(input + 2 * padding, kernel);
  return {input, (input + 2 * padding - kernel) / stride + 1, kernel, stride,
          padding};
}

Axis MakeAvgAxis(int64_t input, int64_t output) {
  CHECK_GT(output, 0);
  CHECK_LE(output, std::numeric_limits<int64_t>::max() / input);
  return {input, output, 0, 0, 0};
}

template <typename T>
__device__ __forceinline__ float FindMaxWindow(const T *__restrict__ x,
                                               Axis height, Axis width,
                                               int64_t base, int64_t row,
                                               int64_t col,
                                               int64_t &best_index) {
  int64_t top = 0;
  int64_t bottom = 0;
  int64_t left = 0;
  int64_t right = 0;
  height.Window(row, top, bottom);
  width.Window(col, left, right);

  best_index = base + top * width.input + left;
  float best_val = common::cuda::Cast<float>(x[best_index]);
  for (int64_t y = top; y < bottom; ++y) {
    for (int64_t j = left; j < right; ++j) {
      const int64_t idx = base + y * width.input + j;
      const float val = common::cuda::Cast<float>(x[idx]);
      if (val > best_val || isnan(val)) {
        best_index = idx;
        best_val = val;
      }
    }
  }
  return best_val;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(const T *__restrict__ x,
                                       T *__restrict__ y, Axis height,
                                       Axis width, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t col = idx % width.output;
  const int64_t row = (idx / width.output) % height.output;
  const int64_t plane = idx / (width.output * height.output);
  const int64_t base = plane * height.input * width.input;
  int64_t best_index = 0;
  const float best_val =
      FindMaxWindow(x, height, width, base, row, col, best_index);
  y[idx] = common::cuda::Cast<T>(best_val);
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ x,
                                        const T *__restrict__ dy,
                                        T *__restrict__ dx, Axis height,
                                        Axis width, int64_t out_count,
                                        int64_t in_count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= out_count) {
    return;
  }
  const int64_t col = idx % width.output;
  const int64_t row = (idx / width.output) % height.output;
  const int64_t plane = idx / (width.output * height.output);
  const int64_t base = plane * height.input * width.input;
  int64_t best_index = 0;
  FindMaxWindow(x, height, width, base, row, col, best_index);
  common::cuda::fastAtomicAdd(dx, best_index, in_count, dy[idx], true);
}

template <typename T>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ x,
                                               T *__restrict__ y, Axis height,
                                               Axis width, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t col = idx % width.output;
  const int64_t row = (idx / width.output) % height.output;
  const int64_t plane = idx / (width.output * height.output);
  const int64_t base = plane * height.input * width.input;

  int64_t top = 0;
  int64_t bottom = 0;
  int64_t left = 0;
  int64_t right = 0;
  height.Window(row, top, bottom);
  width.Window(col, left, right);

  double sum = 0.0;
  for (int64_t r = top; r < bottom; ++r) {
    for (int64_t c = left; c < right; ++c) {
      sum += common::cuda::Cast<double>(x[base + r * width.input + c]);
    }
  }
  const double area = static_cast<double>((bottom - top) * (right - left));
  y[idx] = common::cuda::Cast<T>(sum / area);
}

// Gather-based backward: each thread owns one input element and sums
// contributions from all output windows covering (iy, ix). Zero atomics and
// fully coalesced writes.
template <typename T>
__global__ void AdaptiveAvgPool2dBackwardKernel(const T *__restrict__ dy,
                                                T *__restrict__ dx, Axis height,
                                                Axis width, int64_t in_count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= in_count) {
    return;
  }
  const int64_t ix = idx % width.input;
  const int64_t iy = (idx / width.input) % height.input;
  const int64_t plane = idx / (width.input * height.input);
  const int64_t out_base = plane * height.output * width.output;

  const int64_t oh_min = (iy * height.output) / height.input;
  const int64_t oh_max = ((iy + 1) * height.output - 1) / height.input;
  const int64_t ow_min = (ix * width.output) / width.input;
  const int64_t ow_max = ((ix + 1) * width.output - 1) / width.input;

  double acc = 0.0;
  for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
    int64_t top = 0;
    int64_t bottom = 0;
    height.Window(oh, top, bottom);
    const double win_h = static_cast<double>(bottom - top);
    for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
      int64_t left = 0;
      int64_t right = 0;
      width.Window(ow, left, right);
      const double area = win_h * static_cast<double>(right - left);
      const int64_t out_idx = out_base + oh * width.output + ow;
      acc += common::cuda::Cast<double>(dy[out_idx]) / area;
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

std::vector<int64_t> ValidateOutputShape(const TensorPtr &input,
                                         const TensorPtr &gradient, Axis height,
                                         Axis width) {
  const auto &dims = input->Dims();
  CHECK_LE(height.output, std::numeric_limits<int64_t>::max() / width.output);
  const int64_t spatial = height.output * width.output;
  const auto max_elements = std::numeric_limits<int>::max();
  CHECK_LE(dims[0], max_elements / spatial / dims[1]);
  std::vector<int64_t> out_shape{dims[0], dims[1], height.output, width.output};
  if (gradient != nullptr) {
    CheckTensor(gradient);
    DCHECK(gradient->GetDevice() == input->GetDevice());
    CHECK(gradient->Dtype() == input->Dtype());
    CHECK(gradient->Dims() == out_shape);
  }
  return out_shape;
}

}  // namespace

TensorPtr MaxPool2dForward(TensorPtr x, Spatial k, Spatial s, Spatial p) {
  CheckTensor(x);
  const Axis height = MakeMaxAxis(x->Dims()[2], k.first, s.first, p.first);
  const Axis width = MakeMaxAxis(x->Dims()[3], k.second, s.second, p.second);
  const auto out_shape = ValidateOutputShape(x, nullptr, height, width);

  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto y = std::make_shared<Tensor>(out_shape, dtype, device);
  const int64_t count = y->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(count));
  const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        MaxPool2dForwardKernel<T><<<blocks, threads, 0, stream>>>(
            static_cast<const T *>(x->DataPtr()),
            static_cast<T *>(y->DataPtr()), height, width, count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA MaxPool2dForward");
  return y;
}

TensorPtr MaxPool2dBackward(TensorPtr x, TensorPtr dy, Spatial k, Spatial s,
                            Spatial p) {
  CheckTensor(x);
  const Axis height = MakeMaxAxis(x->Dims()[2], k.first, s.first, p.first);
  const Axis width = MakeMaxAxis(x->Dims()[3], k.second, s.second, p.second);
  ValidateOutputShape(x, dy, height, width);

  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);
  CUDA_CHECK(cudaMemsetAsync(dx->DataPtr(), 0, dx->SizeInBytes(), stream));

  const int64_t out_count = dy->NumElements();
  const int64_t in_count = x->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(out_count));
  const size_t blocks =
      (static_cast<size_t>(out_count) + threads - 1) / threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        MaxPool2dBackwardKernel<T><<<blocks, threads, 0, stream>>>(
            static_cast<const T *>(x->DataPtr()),
            static_cast<const T *>(dy->DataPtr()),
            static_cast<T *>(dx->DataPtr()), height, width, out_count,
            in_count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA MaxPool2dBackward");
  return dx;
}

TensorPtr AdaptiveAvgPool2dForward(TensorPtr x, Spatial out) {
  CheckTensor(x);
  const Axis height = MakeAvgAxis(x->Dims()[2], out.first);
  const Axis width = MakeAvgAxis(x->Dims()[3], out.second);
  const auto out_shape = ValidateOutputShape(x, nullptr, height, width);

  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto y = std::make_shared<Tensor>(out_shape, dtype, device);
  const int64_t count = y->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(count));
  const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AdaptiveAvgPool2dForwardKernel<T><<<blocks, threads, 0, stream>>>(
            static_cast<const T *>(x->DataPtr()),
            static_cast<T *>(y->DataPtr()), height, width, count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AdaptiveAvgPool2dForward");
  return y;
}

TensorPtr AdaptiveAvgPool2dBackward(TensorPtr x, TensorPtr dy, Spatial out) {
  CheckTensor(x);
  const Axis height = MakeAvgAxis(x->Dims()[2], out.first);
  const Axis width = MakeAvgAxis(x->Dims()[3], out.second);
  ValidateOutputShape(x, dy, height, width);

  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);
  const int64_t in_count = dx->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(in_count));
  const size_t blocks = (static_cast<size_t>(in_count) + threads - 1) / threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AdaptiveAvgPool2dBackwardKernel<T><<<blocks, threads, 0, stream>>>(
            static_cast<const T *>(dy->DataPtr()),
            static_cast<T *>(dx->DataPtr()), height, width, in_count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA AdaptiveAvgPool2dBackward");
  return dx;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
