#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cudnn.h>

namespace infini_train::kernels::cuda::vision_cudnn {

inline void Check(cudnnStatus_t status) {
  CHECK_EQ(status, CUDNN_STATUS_SUCCESS) << cudnnGetErrorString(status);
}

template <typename T, cudnnStatus_t (*Create)(T *), cudnnStatus_t (*Destroy)(T)>
class Resource {
 public:
  Resource() { Check(Create(&value)); }
  ~Resource() { Destroy(value); }
  Resource(const Resource &) = delete;
  Resource &operator=(const Resource &) = delete;
  T value;
};

using TensorDesc =
    Resource<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
             cudnnDestroyTensorDescriptor>;

inline int Dim(int64_t dim) {
  CHECK_LE(dim, std::numeric_limits<int>::max());
  return static_cast<int>(dim);
}

inline cudnnHandle_t Handle(const Device &device) {
  using OwnedHandle = Resource<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
  // cuDNN binds the handle to the active device at creation.
  thread_local std::array<std::unique_ptr<OwnedHandle>, 128> handles;
  int active_device;
  CUDA_CHECK(cudaGetDevice(&active_device));
  CHECK_EQ(active_device, device.index());
  auto &owned = handles.at(active_device);
  if (!owned) {
    owned = std::make_unique<OwnedHandle>();
  }
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  Check(cudnnSetStream(owned->value, stream));
  return owned->value;
}

}  // namespace infini_train::kernels::cuda::vision_cudnn
