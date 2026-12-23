#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxStridedDims = 8;

struct StridedCopyMeta {
  int ndim;
  int64_t src_strides[kMaxStridedDims];
  int64_t dst_strides[kMaxStridedDims];
};

void CollapseContiguousDims(const std::vector<int64_t> &dims,
                            const std::vector<int64_t> &strides,
                            std::vector<int64_t> &eff_dims,
                            std::vector<int64_t> &eff_strides) {
  eff_dims.clear();
  eff_strides.clear();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!eff_dims.empty() && eff_strides.back() == strides[i] * dims[i]) {
      eff_dims.back() *= dims[i];
      eff_strides.back() = strides[i];
    } else {
      eff_dims.push_back(dims[i]);
      eff_strides.push_back(strides[i]);
    }
  }
  if (eff_dims.empty()) {
    eff_dims.push_back(1);
    eff_strides.push_back(0);
  }
}

template <typename ElemT>
__global__ void ContiguousGenericKernel(const ElemT *__restrict__ src,
                                        ElemT *__restrict__ dst,
                                        StridedCopyMeta meta,
                                        size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t dst_idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       dst_idx < num_elements; dst_idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(dst_idx);
    int64_t src_offset = 0;
#pragma unroll
    for (int d = 0; d < kMaxStridedDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.dst_strides[d];
        rem %= meta.dst_strides[d];
        src_offset += coord * meta.src_strides[d];
      }
    }
    dst[dst_idx] = src[src_offset];
  }
}

template <typename ElemT>
__global__ void ContiguousHighRankKernel(const ElemT *__restrict__ src,
                                         ElemT *__restrict__ dst,
                                         const int64_t *__restrict__ src_strides,
                                         const int64_t *__restrict__ dst_strides,
                                         int ndim, size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t dst_idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       dst_idx < num_elements; dst_idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(dst_idx);
    int64_t src_offset = 0;
    for (int d = 0; d < ndim; ++d) {
      const int64_t coord = rem / dst_strides[d];
      rem %= dst_strides[d];
      src_offset += coord * src_strides[d];
    }
    dst[dst_idx] = src[src_offset];
  }
}

template <typename ElemT>
void LaunchContiguousGeneric(const void *src, void *dst,
                             const StridedCopyMeta &meta, size_t num_elements,
                             cudaStream_t stream) {
  constexpr size_t kThreads = 256;
  const size_t blocks =
      std::min<size_t>(CEIL_DIV(num_elements, kThreads), size_t{65535});
  ContiguousGenericKernel<ElemT>
      <<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(kThreads),
         0, stream>>>(static_cast<const ElemT *>(src),
                      static_cast<ElemT *>(dst), meta, num_elements);
  CUDA_CHECK(cudaGetLastError());
}

template <typename ElemT>
void LaunchContiguousHighRank(const void *src, void *dst,
                              const std::vector<int64_t> &src_strides,
                              const std::vector<int64_t> &dst_strides,
                              size_t num_elements, cudaStream_t stream) {
  const int ndim = static_cast<int>(src_strides.size());
  std::vector<int64_t> host_meta(2 * static_cast<size_t>(ndim));
  std::copy(src_strides.begin(), src_strides.end(), host_meta.begin());
  std::copy(dst_strides.begin(), dst_strides.end(), host_meta.begin() + ndim);

  int64_t *dev_meta = nullptr;
  const size_t meta_bytes = host_meta.size() * sizeof(int64_t);
  CUDA_CHECK(cudaMallocAsync(&dev_meta, meta_bytes, stream));
  CUDA_CHECK(cudaMemcpyAsync(dev_meta, host_meta.data(), meta_bytes,
                             cudaMemcpyHostToDevice, stream));

  constexpr size_t kThreads = 256;
  const size_t blocks =
      std::min<size_t>(CEIL_DIV(num_elements, kThreads), size_t{65535});
  ContiguousHighRankKernel<ElemT>
      <<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(kThreads),
         0, stream>>>(static_cast<const ElemT *>(src),
                      static_cast<ElemT *>(dst), dev_meta, dev_meta + ndim,
                      ndim, num_elements);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(dev_meta, stream));
}

}  // namespace

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  CHECK_NOTNULL(input);
  if (input->IsContiguous()) {
    return input;
  }

  auto device = input->GetDevice();
  // Note: allocating the output TensorBuffer (`Storage`) is required whenever
  // materializing a non-contiguous input. For `eff_dims.size() <= 8`, metadata
  // is passed by value in `StridedCopyMeta` (zero temporary metadata
  // `cudaMallocAsync` / H2D copy).
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  CollapseContiguousDims(input->Dims(), input->Strides(), eff_dims,
                         eff_strides);

  const auto stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                          infini_train::core::GetDeviceGuardImpl(device.type())
                              ->GetStream(device))
                          ->cuda_stream();
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());

  if (eff_dims.size() <= static_cast<size_t>(kMaxStridedDims)) {
    StridedCopyMeta meta{};
    meta.ndim = static_cast<int>(eff_dims.size());
    int64_t dst_stride = 1;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      meta.dst_strides[d] = dst_stride;
      meta.src_strides[d] = eff_strides[d];
      dst_stride *= eff_dims[d];
    }

    switch (elem_size) {
      case 1:
        LaunchContiguousGeneric<uint8_t>(input->DataPtr(), output->DataPtr(),
                                         meta, num_elements, stream);
        break;
      case 2:
        LaunchContiguousGeneric<uint16_t>(input->DataPtr(), output->DataPtr(),
                                          meta, num_elements, stream);
        break;
      case 4:
        LaunchContiguousGeneric<uint32_t>(input->DataPtr(), output->DataPtr(),
                                          meta, num_elements, stream);
        break;
      case 8:
        LaunchContiguousGeneric<uint64_t>(input->DataPtr(), output->DataPtr(),
                                          meta, num_elements, stream);
        break;
      default:
        LOG(FATAL) << "CUDA Contiguous: unsupported element byte size "
                   << elem_size;
    }
  } else {
    // High-rank fallback (> 8 non-collapsible dims): guarantees no valid View
    // chain can produce an unmaterializable layout on CUDA/HPCC.
    std::vector<int64_t> dst_strides(eff_dims.size(), 1);
    int64_t dst_stride = 1;
    for (int d = static_cast<int>(eff_dims.size()) - 1; d >= 0; --d) {
      dst_strides[static_cast<size_t>(d)] = dst_stride;
      dst_stride *= eff_dims[static_cast<size_t>(d)];
    }
    switch (elem_size) {
      case 1:
        LaunchContiguousHighRank<uint8_t>(input->DataPtr(), output->DataPtr(),
                                          eff_strides, dst_strides,
                                          num_elements, stream);
        break;
      case 2:
        LaunchContiguousHighRank<uint16_t>(input->DataPtr(), output->DataPtr(),
                                           eff_strides, dst_strides,
                                           num_elements, stream);
        break;
      case 4:
        LaunchContiguousHighRank<uint32_t>(input->DataPtr(), output->DataPtr(),
                                           eff_strides, dst_strides,
                                           num_elements, stream);
        break;
      case 8:
        LaunchContiguousHighRank<uint64_t>(input->DataPtr(), output->DataPtr(),
                                           eff_strides, dst_strides,
                                           num_elements, stream);
        break;
      default:
        LOG(FATAL) << "CUDA Contiguous: unsupported element byte size "
                   << elem_size;
    }
  }

  return output;
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Contiguous,
                infini_train::kernels::cuda::Contiguous)
