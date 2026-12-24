#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {
template <typename Word>
__global__ void CopyStridedKernel(const Word *src, Word *dst, StridedIndex from,
                                  StridedIndex to, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    dst[PhysicalIndex(i, to)] = src[PhysicalIndex(i, from)];
  }
}
// A split's backward is a concatenation. Keep pointers and indices in the
// launch parameters for the common three-output case instead of uploading
// per-tensor tables. The logical row includes every axis after the split.
template <typename Word>
struct SourceRows {
  const Word *data;
  StridedIndex index;
  size_t width;
};

template <typename Word>
__global__ void JoinThreeKernel(SourceRows<Word> a, SourceRows<Word> b,
                                SourceRows<Word> c, Word *out, size_t count) {
  const size_t width = a.width + b.width + c.width;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    const size_t row = i / width;
    const size_t col = i % width;
    if (col < a.width) {
      out[i] = a.data[PhysicalIndex(row * a.width + col, a.index)];
    } else if (col < a.width + b.width) {
      out[i] = b.data[PhysicalIndex(row * b.width + col - a.width, b.index)];
    } else {
      out[i] = c.data[PhysicalIndex(row * c.width + col - a.width - b.width,
                                    c.index)];
    }
  }
}
}  // namespace

void JoinThree(Tensor *a, Tensor *b, Tensor *c, Tensor *output, int dim) {
  const auto device = output->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const size_t count = output->NumElements();
  if (!count) {
    return;
  }
  size_t tail = 1;
  for (size_t i = dim + 1; i < output->Dims().size(); ++i) {
    tail *= output->Dims()[i];
  }
  const int blocks = std::min<size_t>((count + 255) / 256, 65535);
  auto launch = [&]<typename Word>() {
    auto rows = [&](const Tensor *part) {
      return SourceRows<Word>{static_cast<const Word *>(part->DataPtr()),
                              MakeIndex(part), tail * part->Dims()[dim]};
    };
    JoinThreeKernel<<<blocks, 256, 0, stream>>>(
        rows(a), rows(b), rows(c), static_cast<Word *>(output->DataPtr()),
        count);
  };
  switch (kDataTypeToSize.at(output->Dtype())) {
    case 1:
      launch.template operator()<uint8_t>();
      break;
    case 2:
      launch.template operator()<uint16_t>();
      break;
    case 4:
      launch.template operator()<uint32_t>();
      break;
    case 8:
      launch.template operator()<uint64_t>();
      break;
    default:
      throw std::invalid_argument("Unsupported CUDA join element width");
  }
  CUDA_CHECK(cudaGetLastError());
}

void CopyStrided(const Tensor *src, Tensor *dst) {
  const auto device = dst->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const size_t count = dst->NumElements();
  if (!count) {
    return;
  }
  const int blocks = std::min<size_t>((count + 255) / 256, 65535);
  auto launch = [&]<typename Word>() {
    CopyStridedKernel<<<blocks, 256, 0, stream>>>(
        static_cast<const Word *>(src->DataPtr()),
        static_cast<Word *>(dst->DataPtr()), MakeIndex(src), MakeIndex(dst),
        count);
  };
  switch (kDataTypeToSize.at(src->Dtype())) {
    case 1:
      launch.template operator()<uint8_t>();
      break;
    case 2:
      launch.template operator()<uint16_t>();
      break;
    case 4:
      launch.template operator()<uint32_t>();
      break;
    case 8:
      launch.template operator()<uint64_t>();
      break;
    default:
      throw std::invalid_argument("Unsupported CUDA copy element width");
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CopyStrided,
                infini_train::kernels::cuda::CopyStrided)

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, JoinThree,
                infini_train::kernels::cuda::JoinThree)
