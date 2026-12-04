#pragma once

#include <cstdint>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda::vision {
using TensorPtr = std::shared_ptr<Tensor>;
inline constexpr int kThreads = 128;

inline cudaStream_t Stream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

inline void CheckLaunch() {
  const auto status = cudaGetLastError();
  CHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}

inline void Check(const TensorPtr &x, Device device, int rank) {
  CHECK(x && x->GetDevice() == device && device.IsCUDA());
  CHECK(x->Dtype() == DataType::kFLOAT32 && x->IsContiguous());
  CHECK_EQ(x->Dims().size(), rank);
  for (auto d : x->Dims()) CHECK_GT(d, 0);
}

inline float *Data(const TensorPtr &x) {
  return x ? static_cast<float *>(x->DataPtr()) : nullptr;
}

inline int64_t Blocks(int64_t size) { return (size + kThreads - 1) / kThreads; }

// All block threads call this routine. Cache the result before allowing the
// next reduction on the same shared storage.
__device__ inline float Sum(float x, float *shared) {
  const int t = threadIdx.x;
  shared[t] = x;
  __syncthreads();
  for (int step = kThreads / 2; step; step /= 2) {
    if (t < step) shared[t] += shared[t + step];
    __syncthreads();
  }
  const float result = shared[0];
  __syncthreads();
  return result;
}
}  // namespace infini_train::kernels::cuda::vision
