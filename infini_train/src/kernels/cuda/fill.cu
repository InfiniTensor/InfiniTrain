#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxFillStridedDims = 8;
constexpr size_t kMaxFillGridBlocks = 65535;
constexpr int kFillThreadsPerBlock = 256;

struct FillStridedMeta {
  int ndim;
  int64_t out_strides[kMaxFillStridedDims];
  int64_t dst_strides[kMaxFillStridedDims];
};

template <typename T>
__global__ void FillKernel(T *__restrict__ data, T value, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

template <typename T, int kVec>
__global__ void FillKernelVec(T *__restrict__ data, uint4 packed_value, T value,
                              size_t size) {
  const size_t num_vecs = size / kVec;
  auto *vec_data = reinterpret_cast<uint4 *>(data);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    vec_data[vid] = packed_value;
  }
  const size_t tail_start = num_vecs * kVec;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillStridedKernel(T *__restrict__ data, T value,
                                  FillStridedMeta meta, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t dst_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxFillStridedDims; ++d) {
      if (d >= meta.ndim) {
        break;
      }
      const int64_t coord = rem / meta.out_strides[d];
      rem %= meta.out_strides[d];
      dst_off += coord * meta.dst_strides[d];
    }
    data[dst_off] = value;
  }
}

}  // namespace

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  CHECK(!HasInternalOverlap(tensor->Dims(), tensor->Strides()))
      << "CUDA Fill: cannot fill tensor with internal storage overlap";

  const size_t num_tokens = tensor->NumElements();
  if (num_tokens == 0) {
    return;
  }
  if (tensor->GetStorage()) {
    tensor->GetStorage()->BumpVersion();
  }

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (tensor->IsContiguous()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          T zero_value;
          std::memset(&zero_value, 0, sizeof(T));
          if (std::memcmp(&casted_value, &zero_value, sizeof(T)) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensor->DataPtr(), 0,
                                       num_tokens * sizeof(T), cuda_stream));
            return;
          }
          T *data_ptr = static_cast<T *>(tensor->DataPtr());
          if constexpr (sizeof(T) <= sizeof(uint4) &&
                        (sizeof(uint4) % sizeof(T)) == 0) {
            constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(T));
            if (num_tokens >= static_cast<size_t>(kVec) &&
                (reinterpret_cast<uintptr_t>(data_ptr) % 16ULL) == 0ULL) {
              T lanes[kVec];
              for (int i = 0; i < kVec; ++i) {
                lanes[i] = casted_value;
              }
              uint4 packed{};
              std::memcpy(&packed, lanes, sizeof(uint4));
              const size_t num_vecs = num_tokens / kVec;
              const int num_blocks = static_cast<int>(std::min(
                  (num_vecs + kFillThreadsPerBlock - 1) / kFillThreadsPerBlock,
                  kMaxFillGridBlocks));
              FillKernelVec<T, kVec>
                  <<<num_blocks, kFillThreadsPerBlock, 0, cuda_stream>>>(
                      data_ptr, packed, casted_value, num_tokens);
              return;
            }
          }
          const int num_blocks = static_cast<int>(std::min(
              (num_tokens + kFillThreadsPerBlock - 1) / kFillThreadsPerBlock,
              kMaxFillGridBlocks));
          FillKernel<T><<<num_blocks, kFillThreadsPerBlock, 0, cuda_stream>>>(
              data_ptr, casted_value, num_tokens);
        },
        "CUDA Fill");
    return;
  }

  const auto coalesced =
      CoalesceDimensions(tensor->Dims(), {tensor->Strides()});
  CHECK_LE(static_cast<int>(coalesced.dims.size()), kMaxFillStridedDims)
      << "CUDA Fill: coalesced ndim exceeds " << kMaxFillStridedDims;
  FillStridedMeta meta{};
  meta.ndim = static_cast<int>(coalesced.dims.size());
  const auto out_strides = ComputeContiguousStrides(coalesced.dims);
  for (int d = 0; d < meta.ndim; ++d) {
    meta.out_strides[d] = out_strides[d];
    meta.dst_strides[d] = coalesced.strides_list[0][d];
  }
  const int num_blocks = static_cast<int>(
      std::min((num_tokens + kFillThreadsPerBlock - 1) / kFillThreadsPerBlock,
               kMaxFillGridBlocks));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        FillStridedKernel<T>
            <<<num_blocks, kFillThreadsPerBlock, 0, cuda_stream>>>(
                static_cast<T *>(tensor->DataPtr()), casted_value, meta,
                num_tokens);
      },
      "CUDA Fill (strided)");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
