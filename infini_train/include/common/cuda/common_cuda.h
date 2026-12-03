#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#ifdef USE_NCCL
#include <nccl.h>
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor_impl.h"

namespace infini_train::common::cuda {

constexpr int kMaxCudaStrideDims = 8;

struct CudaStrideMeta {
  int ndim;
  int64_t dims[kMaxCudaStrideDims];
  int64_t contiguous_strides[kMaxCudaStrideDims];
  int64_t tensor_strides[kMaxCudaStrideDims];
};

inline CudaStrideMeta MakeCudaStrideMeta(const std::vector<int64_t> &dims,
                                           const std::vector<int64_t> &strides) {
  CudaStrideMeta m{};
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxCudaStrideDims)
      << "Tensor rank exceeds kMaxCudaStrideDims (" << kMaxCudaStrideDims
      << ")";
  CHECK_EQ(strides.size(), dims.size());
  m.ndim = ndim;
  auto contig_str = TensorImpl::ComputeContiguousStrides(dims);
  for (int i = 0; i < ndim; ++i) {
    m.dims[i] = dims[i];
    m.contiguous_strides[i] = contig_str[i];
    m.tensor_strides[i] = strides[i];
  }
  return m;
}

__device__ __forceinline__ int64_t
LinearToStridedOffsetCUDA(size_t linear_idx, const CudaStrideMeta &meta) {
  int64_t offset = 0;
  for (int i = 0; i < meta.ndim; ++i) {
    const int64_t coord =
        (static_cast<int64_t>(linear_idx) / meta.contiguous_strides[i]) %
        meta.dims[i];
    offset += coord * meta.tensor_strides[i];
  }
  return offset;
}

inline size_t ChooseBlockSize(size_t num_elements) {
  if (num_elements < 1024) {
    return 64;
  }
  if (num_elements < 65536) {
    return 128;
  }
  if (num_elements < 1048576) {
    return 256;
  }
  return 512;
}

// Common CUDA Macros
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t status = call;                                             \
    if (status != cudaSuccess) {                                           \
      LOG(FATAL) << "CUDA Error: " << cudaGetErrorString(status) << " at " \
                 << __FILE__ << ":" << __LINE__;                           \
    }                                                                      \
  } while (0)

#define CUBLAS_CHECK(call)                                            \
  do {                                                                \
    cublasStatus_t status = call;                                     \
    if (status != CUBLAS_STATUS_SUCCESS) {                            \
      LOG(FATAL) << "CUBLAS Error: " << cublasGetStatusString(status) \
                 << " at " << __FILE__ << ":" << __LINE__;            \
    }                                                                 \
  } while (0)

#define CUDA_DRIVER_CHECK(call)                                     \
  do {                                                              \
    CUresult status = call;                                         \
    if (status != CUresult::CUDA_SUCCESS) {                         \
      const char *err_str = nullptr;                                \
      cuGetErrorString(status, &err_str);                           \
      LOG(FATAL) << "CUDA Driver API error: " << #call              \
                 << " failed with error (" << status                \
                 << "): " << (err_str ? err_str : "Unknown error"); \
    }                                                               \
  } while (0)

#ifdef USE_NCCL
#define NCCL_CHECK(expr)                                                    \
  do {                                                                      \
    ncclResult_t _status = (expr);                                          \
    if (_status != ncclSuccess) {                                           \
      LOG(FATAL) << "NCCL error: " << ncclGetErrorString(_status) << " at " \
                 << __FILE__ << ":" << __LINE__ << " (" << #expr << ")";    \
    }                                                                       \
  } while (0)
#endif

}  // namespace infini_train::common::cuda
