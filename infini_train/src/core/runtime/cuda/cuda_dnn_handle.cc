#include "infini_train/src/core/runtime/cuda/cuda_dnn_handle.h"

#ifdef USE_CUDNN

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::core::cuda {

CudaDnnHandle::CudaDnnHandle(Stream *stream) {
  auto *cuda_stream = dynamic_cast<CudaStream *>(stream);
  CHECK_NOTNULL(cuda_stream);
  CUDNN_CHECK(cudnnCreate(&cudnn_handle_));
  CUDNN_CHECK(cudnnSetStream(cudnn_handle_, cuda_stream->cuda_stream()));
}

CudaDnnHandle::~CudaDnnHandle() {
  // Do nothing.
}

cudnnHandle_t CudaDnnHandle::cudnn_handle() const { return cudnn_handle_; }

}  // namespace infini_train::core::cuda

#endif  // USE_CUDNN
