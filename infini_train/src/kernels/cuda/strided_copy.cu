#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxStridedDims = 12;

struct StridedCopyMeta {
  int ndim;
  int64_t shape[kMaxStridedDims];
  int64_t src_strides[kMaxStridedDims];
  int64_t dst_strides[kMaxStridedDims];
  int64_t lin_strides[kMaxStridedDims];
};

StridedCopyMeta MakeMeta(const std::shared_ptr<Tensor> &src,
                         const std::shared_ptr<Tensor> &dst) {
  const auto &dims = src->Dims();
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxStridedDims)
      << "StridedCopy ndim exceeds kMaxStridedDims (" << kMaxStridedDims << ")";
  StridedCopyMeta meta{};
  meta.ndim = ndim;
  int64_t lin = 1;
  for (int i = ndim - 1; i >= 0; --i) {
    meta.shape[i] = dims[i];
    meta.src_strides[i] = src->Strides()[i];
    meta.dst_strides[i] = dst->Strides()[i];
    meta.lin_strides[i] = lin;
    lin *= dims[i];
  }
  return meta;
}

template <typename T, bool DstContiguous>
__global__ void StridedCopyKernel(const T *__restrict__ src,
                                  T *__restrict__ dst, StridedCopyMeta meta,
                                  int64_t numel) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t rem = idx;
    int64_t src_off = 0;
    int64_t dst_off = 0;
#pragma unroll
    for (int i = 0; i < meta.ndim; ++i) {
      const int64_t coord = rem / meta.lin_strides[i];
      rem %= meta.lin_strides[i];
      src_off += coord * meta.src_strides[i];
      if constexpr (!DstContiguous) {
        dst_off += coord * meta.dst_strides[i];
      }
    }
    if constexpr (DstContiguous) {
      dst[idx] = src[src_off];
    } else {
      dst[dst_off] = src[src_off];
    }
  }
}

template <typename T>
void LaunchStridedCopy(const std::shared_ptr<Tensor> &src,
                       const std::shared_ptr<Tensor> &dst,
                       cudaStream_t stream) {
  const int64_t numel = static_cast<int64_t>(src->NumElements());
  const StridedCopyMeta meta = MakeMeta(src, dst);
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<int64_t>((numel + threads - 1) / threads, 65535));
  const auto *src_ptr = static_cast<const T *>(src->DataPtr());
  auto *dst_ptr = static_cast<T *>(dst->DataPtr());
  if (dst->IsContiguous()) {
    StridedCopyKernel<T, true>
        <<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, meta, numel);
  } else {
    StridedCopyKernel<T, false>
        <<<blocks, threads, 0, stream>>>(src_ptr, dst_ptr, meta, numel);
  }
}

}  // namespace

void StridedCopy(const std::shared_ptr<Tensor> &src,
                 const std::shared_ptr<Tensor> &dst) {
  CHECK(src->Dims() == dst->Dims()) << "StridedCopy shape mismatch.";
  CHECK(src->Dtype() == dst->Dtype()) << "StridedCopy dtype mismatch.";
  CHECK(src->GetDevice() == dst->GetDevice()) << "StridedCopy device mismatch.";
  if (src->NumElements() == 0) {
    return;
  }

  auto device = src->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t elem_size = kDataTypeToSize.at(src->Dtype());
  switch (elem_size) {
    case 1:
      LaunchStridedCopy<uint8_t>(src, dst, cuda_stream);
      break;
    case 2:
      LaunchStridedCopy<uint16_t>(src, dst, cuda_stream);
      break;
    case 4:
      LaunchStridedCopy<uint32_t>(src, dst, cuda_stream);
      break;
    case 8:
      LaunchStridedCopy<uint64_t>(src, dst, cuda_stream);
      break;
    default:
      LOG(FATAL) << "Unsupported element size in CUDA StridedCopy: "
                 << elem_size;
  }
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                infini_train::kernels::cuda::StridedCopy)
