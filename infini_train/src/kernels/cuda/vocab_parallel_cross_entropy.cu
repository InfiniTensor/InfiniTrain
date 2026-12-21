#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename Tinput, typename Tindex>
__global__ void VocabParallelCrossEntropyBackwardKernel(
    const Tinput *__restrict__ softmax_local,     // [rows, V_local]
    Tinput *__restrict__ grad_input,              // [rows, V_local]
    const Tindex *__restrict__ masked_target,     // [rows]
    const Tinput *__restrict__ target_mask_row,   // [rows]
    const Tinput *__restrict__ valid_mask_local,  // [1, V_local] or null
    const Tinput *__restrict__ dloss_buf,         // [1] or [rows]
    int64_t rows, int64_t V_local, bool dloss_is_scalar,
    float one_minus_label_smoothing,  // 1 - label_smoothing
    float smoothing_term              // label_smoothing / vocab_size_original
) {
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const float dm =
        common::cuda::Cast<float>(dloss_buf[dloss_is_scalar ? 0 : r]);
    const float vm_row = 1.0f - common::cuda::Cast<float>(target_mask_row[r]);
    const float row_scale = dm * one_minus_label_smoothing * vm_row;
    const int64_t target_class = masked_target[r];

    for (int64_t j = threadIdx.x; j < V_local; j += blockDim.x) {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(V_local) +
                         static_cast<size_t>(j);
      const float s = common::cuda::Cast<float>(softmax_local[idx]);
      const float vm = valid_mask_local
                           ? common::cuda::Cast<float>(valid_mask_local[j])
                           : 1.0f;

      float grad = dm * s;
      if (j == target_class) {
        grad -= row_scale;
      }
      grad -= dm * smoothing_term * vm;
      grad_input[idx] = common::cuda::Cast<Tinput>(grad * vm);
    }
  }
}

std::shared_ptr<Tensor> VocabParallelCrossEntropyBackward(
    const std::shared_ptr<Tensor> &grad_output,       // [rows]
    const std::shared_ptr<Tensor> &softmax_local,     // [rows, V_local]
    const std::shared_ptr<Tensor> &target_mask,       // [rows]
    const std::shared_ptr<Tensor> &masked_target,     // [rows]，int64
    const std::shared_ptr<Tensor> &valid_mask_local,  // [1, V_local]
    const int64_t vocab_size_local, const int64_t vocab_size_original,
    float label_smoothing) {
  auto device = grad_output->GetDevice();
  auto grad_input = std::make_shared<Tensor>(softmax_local->Dims(),
                                             softmax_local->Dtype(), device);
  if (vocab_size_local == 0) return grad_input;
  const int64_t rows = softmax_local->NumElements() / vocab_size_local;
  CHECK_EQ(masked_target->NumElements(), rows);
  CHECK_EQ(target_mask->NumElements(), rows);
  if (valid_mask_local) {
    CHECK_EQ(valid_mask_local->NumElements(), vocab_size_local);
  }
  if (rows == 0) return grad_input;
  const bool dloss_is_scalar = grad_output->NumElements() == 1;
  CHECK(dloss_is_scalar || grad_output->NumElements() == rows)
      << "grad_output must be scalar or length rows";

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const float one_minus_label_smoothing = 1.0f - label_smoothing;
  const float smoothing_term =
      (label_smoothing > 0.f && vocab_size_original > 0)
          ? (label_smoothing / static_cast<float>(vocab_size_original))
          : 0.0f;

  constexpr int threads_per_block = 256;
  const int num_blocks =
      std::min<int64_t>(rows, std::numeric_limits<int>::max());

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {masked_target->Dtype(), softmax_local->Dtype()},
      [=]<typename Tindex, typename Tinput>() {
        const Tinput *softmax_ptr =
            static_cast<const Tinput *>(softmax_local->DataPtr());
        const Tinput *tmask_ptr =
            static_cast<const Tinput *>(target_mask->DataPtr());
        const Tinput *vml_ptr =
            valid_mask_local
                ? static_cast<const Tinput *>(valid_mask_local->DataPtr())
                : nullptr;
        const Tindex *mtarget_ptr =
            static_cast<const Tindex *>(masked_target->DataPtr());
        const Tinput *grad_output_ptr =
            static_cast<const Tinput *>(grad_output->DataPtr());
        Tinput *grad_input_ptr = static_cast<Tinput *>(grad_input->DataPtr());

        VocabParallelCrossEntropyBackwardKernel<<<num_blocks, threads_per_block,
                                                  0, cuda_stream>>>(
            softmax_ptr, grad_input_ptr, mtarget_ptr, tmask_ptr, vml_ptr,
            grad_output_ptr, rows, vocab_size_local, dloss_is_scalar,
            one_minus_label_smoothing, smoothing_term);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA VocabParallelCrossEntropyBackward");

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VOCAB_PARALLEL_CROSS_ENTROPY_KERNEL(kernel_name) \
  REGISTER_KERNEL_WITH_CAPABILITIES(                                   \
      infini_train::Device::DeviceType::kCUDA, kernel_name,            \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_CUDA_VOCAB_PARALLEL_CROSS_ENTROPY_KERNEL(
    VocabParallelCrossEntropyBackward)

#undef REGISTER_CUDA_VOCAB_PARALLEL_CROSS_ENTROPY_KERNEL
