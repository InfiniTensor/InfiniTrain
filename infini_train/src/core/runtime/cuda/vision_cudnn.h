#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace infini_train {
class Tensor;
}

namespace infini_train::core::cuda {

enum class ConvPass { kForward, kInputGrad, kWeightGrad };

// The gradient replaces its corresponding tensor in the (x, w, y) triplet.
bool TryCudnnConv(ConvPass pass, cudaStream_t stream, Tensor &input,
                  Tensor &weight, Tensor &output, int64_t stride_h,
                  int64_t stride_w, int64_t pad_h, int64_t pad_w,
                  bool deterministic = true);

void CudnnBatchNormForward(cudaStream_t stream, Tensor &input, Tensor &weight,
                           Tensor &bias, Tensor &output, Tensor &running_mean,
                           Tensor &running_var, Tensor &mean, Tensor &invstd,
                           float momentum, float eps);

void CudnnBatchNormBackward(cudaStream_t stream, Tensor &input, Tensor &weight,
                            Tensor &mean, Tensor &invstd, Tensor &dy,
                            Tensor &dx, Tensor &dw, Tensor &db, float eps);

}  // namespace infini_train::core::cuda
