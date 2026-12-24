#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/views.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
using views::SliceForward;

// Invert a single-axis slice directly into the input gradient. Each
// destination is written once, including gaps, even for a transposed dy.
template <class T>
__global__ void SliceGrad(const T *dy, T *dx, StrideIndex layout, int n,
                          int width, int inner, int start, int count,
                          int step) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = i / inner;
  int delta = row % width - start;
  T value = static_cast<T>(0);
  if (delta >= 0 && delta % step == 0 && delta / step < count) {
    int j = (row / width * count + delta / step) * inner + i % inner;
    value = dy[layout.Offset(j)];
  }
  dx[i] = value;
}

std::shared_ptr<Tensor> SliceBackward(std::shared_ptr<Tensor> grad,
                                      std::shared_ptr<Tensor> input,
                                      std::vector<int64_t> starts,
                                      std::vector<int64_t> ends,
                                      std::vector<int64_t> steps) {
  const auto &dims = input->Dims();
  auto fallback = [&] {
    return views::SliceBackward(grad, input, starts, ends, steps);
  };
  auto n = input->NumElements();
  if (!n || n > INT32_MAX - 256 || !grad->NumElements() || dims.size() > 16 ||
      starts.size() != dims.size() || ends.size() != dims.size() ||
      steps.size() != dims.size())
    return fallback();
  size_t axis = dims.size();
  int inner = 1;
  for (size_t j = 0; j < dims.size(); ++j) {
    if (starts[j] != 0 || ends[j] != dims[j] || steps[j] != 1) {
      if (axis != dims.size() || steps[j] > INT32_MAX) return fallback();
      axis = j;
    } else if (axis != dims.size()) {
      inner *= dims[j];
    }
  }
  if (axis == dims.size()) return fallback();
  CHECK(SliceForward(input, starts, ends, steps)->Dims() == grad->Dims());
  auto device = grad->GetDevice();
  auto dx = std::make_shared<Tensor>(dims, grad->Dtype(), device);
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  auto layout = IndexOf(*grad);
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      grad->Dtype(),
      [&]<class T>() {
        SliceGrad<<<(n + 255) / 256, 256, 0, stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(dx->DataPtr()), layout, n, dims[axis], inner,
            starts[axis], grad->Dims()[axis], steps[axis]);
      },
      "CUDA SliceBackward");
  CUDA_CHECK(cudaGetLastError());
  return dx;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SLICE_KERNEL(SliceForward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CUDA_SLICE_KERNEL
