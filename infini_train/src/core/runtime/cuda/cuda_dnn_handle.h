#pragma once

#ifdef USE_CUDNN

#include "infini_train/include/core/runtime/runtime_common.h"

#include <cudnn.h>

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::cuda {

class CudaDnnHandle : public DnnHandle {
 public:
  explicit CudaDnnHandle(Stream *stream);

  // NOTE:
  // Like CudaStream and CudaBlasHandle, CudaDnnHandle is deliberately
  // "leaked" rather than destroyed during static teardown because global
  // destructors can run after the CUDA runtime has already been torn down.
  ~CudaDnnHandle() override;

  cudnnHandle_t cudnn_handle() const;

 private:
  cudnnHandle_t cudnn_handle_ = nullptr;
};

}  // namespace infini_train::core::cuda

#endif  // USE_CUDNN
