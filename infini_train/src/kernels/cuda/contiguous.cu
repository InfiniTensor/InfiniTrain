#include <stddef.h>
#include <stdint.h>

#include <memory>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T>
__global__ void ContiguousTypedKernel(const T *__restrict__ input,
                                      T *__restrict__ output,
                                      StridedIndex layout,
                                      size_t num_elements) {
  const size_t output_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= num_elements) {
    return;
  }
  output[output_index] =
      input[layout.Offset(static_cast<int64_t>(output_index))];
}

__global__ void ContiguousByteInlineKernel(const uint8_t *__restrict__ input,
                                           uint8_t *__restrict__ output,
                                           StridedIndex layout,
                                           size_t num_elements,
                                           size_t item_size) {
  const size_t output_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= num_elements) {
    return;
  }
  const size_t input_index =
      static_cast<size_t>(layout.Offset(static_cast<int64_t>(output_index)));
  for (size_t byte = 0; byte < item_size; ++byte) {
    output[output_index * item_size + byte] =
        input[input_index * item_size + byte];
  }
}

__global__ void ContiguousForwardHighRankKernel(
    const uint8_t *input, uint8_t *output, const int64_t *dims,
    const int64_t *input_strides, int64_t rank, size_t num_elements,
    size_t item_size) {
  const size_t output_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= num_elements) {
    return;
  }

  size_t remaining = output_index;
  size_t input_index = 0;
  for (int64_t dim = rank; dim > 0; --dim) {
    const size_t extent = static_cast<size_t>(dims[dim - 1]);
    const size_t index = remaining % extent;
    remaining /= extent;
    input_index += index * static_cast<size_t>(input_strides[dim - 1]);
  }

  for (size_t byte = 0; byte < item_size; ++byte) {
    output[output_index * item_size + byte] =
        input[input_index * item_size + byte];
  }
}

bool TryBuildVectorizedLayout(const void *in_ptr, const void *out_ptr,
                              size_t item_size, size_t num_elements,
                              const StridedIndex &layout,
                              StridedIndex *vec_layout,
                              size_t *vec_num_elements) {
  if (item_size == 0 || item_size > 16 || (16 % item_size) != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(in_ptr) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(out_ptr) % 16) != 0) {
    return false;
  }
  const int64_t elem_per_vec = static_cast<int64_t>(16 / item_size);
  if ((num_elements % static_cast<size_t>(elem_per_vec)) != 0) {
    return false;
  }
  if (layout.rank == 0) {
    *vec_layout = StridedIndex{};
    *vec_num_elements = num_elements / static_cast<size_t>(elem_per_vec);
    return true;
  }
  const int last = layout.rank - 1;
  if (layout.strides[last] != 1 || (layout.sizes[last] % elem_per_vec) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((layout.strides[d] % elem_per_vec) != 0) {
      return false;
    }
  }
  *vec_layout = layout;
  vec_layout->sizes[last] /= elem_per_vec;
  if (vec_layout->use_fast_divmod) {
    vec_layout->divmod[last].Init(
        static_cast<uint32_t>(vec_layout->sizes[last]));
  }
  for (int d = 0; d < last; ++d) {
    vec_layout->strides[d] /= elem_per_vec;
  }
  *vec_num_elements = num_elements / static_cast<size_t>(elem_per_vec);
  return true;
}

}  // namespace

std::shared_ptr<Tensor> ContiguousForward(
    const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  const auto &dims = input->Dims();
  const auto &input_strides = input->Strides();
  CHECK_EQ(dims.size(), input_strides.size());
  auto device = input->GetDevice();
  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();

  const size_t item_size = input->SizeInBytes() / num_elements;
  constexpr int kThreadsPerBlock = 256;

  StridedIndex layout;
  if (BuildCoalescedStridedIndex(*input, &layout)) {
    StridedIndex vec_layout;
    size_t vec_num_elements = 0;
    if (TryBuildVectorizedLayout(input->DataPtr(), output->DataPtr(), item_size,
                                 num_elements, layout, &vec_layout,
                                 &vec_num_elements)) {
      const int num_blocks = static_cast<int>(
          (vec_num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
      ContiguousTypedKernel<uint4><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
          static_cast<const uint4 *>(input->DataPtr()),
          static_cast<uint4 *>(output->DataPtr()), vec_layout,
          vec_num_elements);
      return output;
    }

    const int num_blocks = static_cast<int>(
        (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
    switch (item_size) {
      case 1:
        ContiguousTypedKernel<uint8_t>
            <<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                static_cast<const uint8_t *>(input->DataPtr()),
                static_cast<uint8_t *>(output->DataPtr()), layout,
                num_elements);
        break;
      case 2:
        ContiguousTypedKernel<uint16_t>
            <<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                static_cast<const uint16_t *>(input->DataPtr()),
                static_cast<uint16_t *>(output->DataPtr()), layout,
                num_elements);
        break;
      case 4:
        ContiguousTypedKernel<uint32_t>
            <<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                static_cast<const uint32_t *>(input->DataPtr()),
                static_cast<uint32_t *>(output->DataPtr()), layout,
                num_elements);
        break;
      case 8:
        ContiguousTypedKernel<uint64_t>
            <<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                static_cast<const uint64_t *>(input->DataPtr()),
                static_cast<uint64_t *>(output->DataPtr()), layout,
                num_elements);
        break;
      default:
        ContiguousByteInlineKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            static_cast<const uint8_t *>(input->DataPtr()),
            static_cast<uint8_t *>(output->DataPtr()), layout, num_elements,
            item_size);
        break;
    }
    return output;
  }

  // Fallback for collapsed rank > StridedIndex::kMaxRank.
  int64_t *metadata = nullptr;
  const size_t metadata_size = 2 * dims.size() * sizeof(int64_t);
  cudaMallocAsync(&metadata, metadata_size, stream);
  cudaMemcpyAsync(metadata, dims.data(), dims.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(metadata + dims.size(), input_strides.data(),
                  input_strides.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);

  const int num_blocks = static_cast<int>(
      (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
  ContiguousForwardHighRankKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
      static_cast<const uint8_t *>(input->DataPtr()),
      static_cast<uint8_t *>(output->DataPtr()), metadata,
      metadata + dims.size(), static_cast<int64_t>(dims.size()), num_elements,
      item_size);
  cudaFreeAsync(metadata, stream);
  return output;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONTIGUOUS_KERNEL(ContiguousForward)

#undef REGISTER_CUDA_CONTIGUOUS_KERNEL
