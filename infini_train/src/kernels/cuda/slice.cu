#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void SliceForwardKernel(const T *input, T *output,
                                   const int64_t *new_dims,
                                   const int64_t *starts, const int64_t *steps,
                                   const int64_t *in_strides,
                                   const int64_t *out_strides, int num_dims,
                                   int64_t total_elements) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
  }

  output[out_idx] = input[in_index];
}

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  const auto &dims = input->Dims();
  const int num_dims = static_cast<int>(dims.size());
  const auto new_dims = layout::SliceShape(dims, starts, ends, steps);

  auto dtype = input->Dtype();
  auto new_tensor =
      std::make_shared<Tensor>(new_dims, dtype, input->GetDevice());
  const auto total_elements = new_tensor->NumElements();
  if (total_elements == 0) return new_tensor;
  if (dims.empty()) {
    new_tensor->CopyFrom(*input);
    return new_tensor;
  }
  const auto &src_strides = input->Strides();
  const auto &dst_strides = new_tensor->Strides();

  int64_t *new_dims_dev, *starts_dev, *steps_dev, *input_strides_dev,
      *output_strides_dev;

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  const size_t bytes = dims.size() * sizeof(int64_t);
  CUDA_CHECK(cudaMallocAsync(&new_dims_dev, 5 * bytes, stream));
  starts_dev = new_dims_dev + num_dims;
  steps_dev = starts_dev + num_dims;
  input_strides_dev = steps_dev + num_dims;
  output_strides_dev = input_strides_dev + num_dims;

  CUDA_CHECK(cudaMemcpyAsync(new_dims_dev, new_dims.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(starts_dev, starts.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(steps_dev, steps.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(input_strides_dev, src_strides.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(output_strides_dev, dst_strides.data(), bytes,
                             cudaMemcpyHostToDevice, stream));

  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dtype,
      [=]<typename T>() {
        SliceForwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(new_tensor->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev, num_dims,
            total_elements);
      },
      "CUDA SliceForward");

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(new_dims_dev, stream));

  return new_tensor;
}

template <typename T>
__global__ void SliceBackwardKernel(const T *grad_output, T *grad_input,
                                    const int64_t *new_dims,
                                    const int64_t *starts, const int64_t *steps,
                                    const int64_t *in_strides,
                                    const int64_t *out_strides, int num_dims,
                                    int64_t total_elements) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
  }
  grad_input[in_index] = grad_output[out_idx];
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  const auto &dims = input->Dims();
  const int num_dims = static_cast<int>(dims.size());
  const auto new_dims = layout::SliceShape(dims, starts, ends, steps);

  if (grad_output->Dims() != new_dims)
    throw std::invalid_argument("Slice gradient shape mismatch");
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output_dtype,
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);

  const auto total_elements = grad_output->NumElements();
  if (total_elements == 0) return grad_input;
  if (dims.empty()) {
    grad_input->CopyFrom(*grad_output);
    return grad_input;
  }
  const auto &src_strides = grad_input->Strides();
  const auto dst_strides = layout::ContiguousStrides(new_dims);

  int64_t *new_dims_dev, *starts_dev, *steps_dev, *input_strides_dev,
      *output_strides_dev;

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t bytes = dims.size() * sizeof(int64_t);
  CUDA_CHECK(cudaMallocAsync(&new_dims_dev, 5 * bytes, stream));
  starts_dev = new_dims_dev + num_dims;
  steps_dev = starts_dev + num_dims;
  input_strides_dev = steps_dev + num_dims;
  output_strides_dev = input_strides_dev + num_dims;

  CUDA_CHECK(cudaMemcpyAsync(new_dims_dev, new_dims.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(starts_dev, starts.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(steps_dev, steps.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(input_strides_dev, src_strides.data(), bytes,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(output_strides_dev, dst_strides.data(), bytes,
                             cudaMemcpyHostToDevice, stream));

  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      grad_output_dtype,
      [=]<typename T>() {
        SliceBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev, num_dims,
            total_elements);
      },
      "CUDA SliceBackward");

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(new_dims_dev, stream));

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SLICE_KERNEL(kernel_name)             \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_CUDA_SLICE_KERNEL(SliceForward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CUDA_SLICE_KERNEL
