#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using infini_train::common::cuda::Cast;

constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();
constexpr float kQuietNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int64_t kMaxCrossEntropyBlocks = 65535;
constexpr int kSmallBlockSize = 256;
constexpr int kLargeBlockSize = 512;
constexpr int64_t kLargeVocabThreshold = 2048;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

template <typename VecT>
inline bool IsAlignedTo(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % alignof(VecT)) == 0ULL;
}

template <typename T, int kVec>
__device__ __forceinline__ void LoadFloatVec(const T *ptr, float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
      const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void StoreFloatVec(T *ptr, const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      AlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v;
    } else {
      AlignedVec<float, 4> v0;
      AlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else {
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
  }
}

struct OnlineSoftmax {
  float max_val;
  float sum_exp;
};

__device__ __forceinline__ OnlineSoftmax CombineOnlineSoftmax(OnlineSoftmax a,
                                                              OnlineSoftmax b) {
  if (a.sum_exp == 0.0f) {
    return b;
  }
  if (b.sum_exp == 0.0f) {
    return a;
  }
  if (a.max_val >= b.max_val) {
    return {a.max_val, a.sum_exp + b.sum_exp * __expf(b.max_val - a.max_val)};
  }
  return {b.max_val, b.sum_exp + a.sum_exp * __expf(a.max_val - b.max_val)};
}

__device__ __forceinline__ OnlineSoftmax
UpdateOnlineSoftmaxScalar(OnlineSoftmax state, float x) {
  if (x == kNegativeInfinity) {
    return state;
  }
  if (state.sum_exp == 0.0f) {
    return {x, 1.0f};
  }
  if (x > state.max_val) {
    return {x, state.sum_exp * __expf(state.max_val - x) + 1.0f};
  }
  return {state.max_val, state.sum_exp + __expf(x - state.max_val)};
}

template <int kVec>
__device__ __forceinline__ OnlineSoftmax
UpdateOnlineSoftmaxVec(OnlineSoftmax state, const float (&vals)[kVec]) {
  float v_max = vals[0];
#pragma unroll
  for (int i = 1; i < kVec; ++i) {
    v_max = fmaxf(v_max, vals[i]);
  }
  if (v_max == kNegativeInfinity) {
    return state;
  }
  float new_max = state.max_val;
  if (state.sum_exp == 0.0f) {
    new_max = v_max;
  } else if (v_max > state.max_val) {
    state.sum_exp *= __expf(state.max_val - v_max);
    new_max = v_max;
  }
  float v_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    v_sum += __expf(vals[i] - new_max);
  }
  return {new_max, state.sum_exp + v_sum};
}

template <int BLOCK_SIZE>
__device__ __forceinline__ void BlockReduceOnlineSoftmax(
    OnlineSoftmax val, OnlineSoftmax *shared_buf, int tid) {
  shared_buf[tid] = val;
  __syncthreads();
  for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_buf[tid] =
          CombineOnlineSoftmax(shared_buf[tid], shared_buf[tid + stride]);
    }
    __syncthreads();
  }
}

struct RowStrided2D {
  std::shared_ptr<Tensor> tensor;
  int64_t row_stride;
  bool is_padded;
};

RowStrided2D PrepareRowStrided2D(const std::shared_ptr<Tensor> &tensor,
                                 int64_t bs, int64_t num_classes,
                                 const char *op_name) {
  if (tensor->IsContiguous()) {
    return {tensor, num_classes, false};
  }
  if (!StrideFeedback::Instance().ForceContiguousFallback()) {
    auto vs = ComputeViewStrides(tensor->Dims(), tensor->Strides(),
                                 {bs, num_classes});
    if (vs.has_value() && (*vs)[1] == 1 && (*vs)[0] >= num_classes) {
      StrideFeedback::Instance().RecordZeroCopyHit(op_name);
      return {tensor, (*vs)[0], (*vs)[0] > num_classes};
    }
  }
  auto contig = tensor->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  return {contig, num_classes, false};
}

std::shared_ptr<Tensor> AllocatePaddedGrad(const std::vector<int64_t> &dims,
                                           int64_t bs, int64_t row_stride,
                                           bool is_padded, DataType dtype,
                                           Device device) {
  if (!is_padded) {
    return std::make_shared<Tensor>(dims, dtype, device);
  }
  auto buf = std::make_shared<Tensor>(std::vector<int64_t>{bs, row_stride},
                                      dtype, device);
  std::vector<int64_t> strides(dims.size(), 1);
  if (dims.size() >= 2) {
    strides[dims.size() - 2] = row_stride;
    for (int64_t i = static_cast<int64_t>(dims.size()) - 3; i >= 0; --i) {
      strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] *
                                        dims[static_cast<size_t>(i + 1)];
    }
  }
  return std::make_shared<Tensor>(buf->GetStorage(), 0, dims, strides, dtype);
}

template <int BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyForwardKernel(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, float *__restrict__ loss_ptr,
    float *__restrict__ lse_ptr, int64_t bs, int64_t num_classes,
    int64_t row_stride) {
  __shared__ OnlineSoftmax shared_buf[BLOCK_SIZE];
  const int tid = threadIdx.x;

  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;

    OnlineSoftmax state{kNegativeInfinity, 0.0f};
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
      state = UpdateOnlineSoftmaxScalar(
          state, Cast<float>(row_ptr[static_cast<size_t>(i)]));
    }
    BlockReduceOnlineSoftmax<BLOCK_SIZE>(state, shared_buf, tid);

    if (tid == 0) {
      const OnlineSoftmax res = shared_buf[0];
      const size_t target_class = static_cast<size_t>(target_ptr[sample_idx]);
      const float log_sum = logf(res.sum_exp);
      const float target_val = Cast<float>(row_ptr[target_class]) - res.max_val;
      loss_ptr[sample_idx] = log_sum - target_val;
      if (lse_ptr != nullptr) {
        lse_ptr[sample_idx] =
            (res.sum_exp > 0.0f) ? (res.max_val + log_sum) : kQuietNaN;
      }
    }
    __syncthreads();
  }
}

template <int BLOCK_SIZE, int kVec, typename TargetType, typename InputType,
          bool kAlignedRows = true, bool kStrideAligned = true>
__global__ void CrossEntropyForwardKernelVec(
    const InputType *__restrict__ input_ptr,
    const TargetType *__restrict__ target_ptr, float *__restrict__ loss_ptr,
    float *__restrict__ lse_ptr, int64_t bs, int64_t num_classes,
    int64_t row_stride) {
  __shared__ OnlineSoftmax shared_buf[BLOCK_SIZE];
  const int tid = threadIdx.x;

  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;

    OnlineSoftmax state{kNegativeInfinity, 0.0f};
    if constexpr (kAlignedRows) {
      const int64_t num_vecs = num_classes / kVec;
      for (int64_t vc = tid; vc < num_vecs; vc += BLOCK_SIZE) {
        float vals[kVec];
        LoadFloatVec<InputType, kVec>(row_ptr + static_cast<size_t>(vc) * kVec,
                                      vals);
        state = UpdateOnlineSoftmaxVec<kVec>(state, vals);
      }
    } else {
      const int64_t head =
          kStrideAligned
              ? 0
              : static_cast<int64_t>((static_cast<size_t>(kVec) -
                                      (base % static_cast<size_t>(kVec))) %
                                     static_cast<size_t>(kVec));
      const int64_t num_vecs = (num_classes - head) / kVec;
      const int64_t tail_start = head + num_vecs * kVec;
      if constexpr (!kStrideAligned) {
        if (tid < head) {
          state = UpdateOnlineSoftmaxScalar(
              state, Cast<float>(row_ptr[static_cast<size_t>(tid)]));
        }
      }
      for (int64_t vc = tid; vc < num_vecs; vc += BLOCK_SIZE) {
        float vals[kVec];
        LoadFloatVec<InputType, kVec>(
            row_ptr + static_cast<size_t>(head + vc * kVec), vals);
        state = UpdateOnlineSoftmaxVec<kVec>(state, vals);
      }
      if (tid < num_classes - tail_start) {
        state = UpdateOnlineSoftmaxScalar(
            state, Cast<float>(row_ptr[static_cast<size_t>(tail_start + tid)]));
      }
    }
    BlockReduceOnlineSoftmax<BLOCK_SIZE>(state, shared_buf, tid);

    if (tid == 0) {
      const OnlineSoftmax res = shared_buf[0];
      const size_t target_class = static_cast<size_t>(target_ptr[sample_idx]);
      const float log_sum = logf(res.sum_exp);
      const float target_val = Cast<float>(row_ptr[target_class]) - res.max_val;
      loss_ptr[sample_idx] = log_sum - target_val;
      if (lse_ptr != nullptr) {
        lse_ptr[sample_idx] =
            (res.sum_exp > 0.0f) ? (res.max_val + log_sum) : kQuietNaN;
      }
    }
    __syncthreads();
  }
}

template <int BLOCK_SIZE, typename InputType>
__global__ void CrossEntropyMeanKernel(const float *__restrict__ batched_loss,
                                       InputType *__restrict__ loss_out,
                                       int64_t bs) {
  __shared__ double shared_sum[BLOCK_SIZE];
  const int tid = threadIdx.x;
  double local_sum = 0.0;
  for (int64_t i = tid; i < bs; i += BLOCK_SIZE) {
    local_sum += static_cast<double>(batched_loss[i]);
  }
  shared_sum[tid] = local_sum;
  __syncthreads();
  for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sum[tid] += shared_sum[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float mean =
        bs > 0 ? static_cast<float>(shared_sum[0] / static_cast<double>(bs))
               : kQuietNaN;
    loss_out[0] = Cast<InputType>(mean);
  }
}

template <int BLOCK_SIZE, typename TargetType, typename InputType>
void LaunchCrossEntropyForwardBlock(const InputType *input_ptr,
                                    const TargetType *target_ptr,
                                    float *batched_loss_ptr, float *lse_ptr,
                                    int64_t bs, int64_t num_classes,
                                    int64_t row_stride, int num_blocks,
                                    cudaStream_t stream) {
  if constexpr (std::is_same_v<InputType, float> ||
                std::is_same_v<InputType, __nv_bfloat16> ||
                std::is_same_v<InputType, __half>) {
    constexpr int kVec = std::is_same_v<InputType, float> ? 4 : 8;
    if (num_classes >= kVec && IsAligned16(input_ptr)) {
      const bool stride_aligned = (row_stride % kVec) == 0;
      if (stride_aligned && (num_classes % kVec) == 0) {
        CrossEntropyForwardKernelVec<BLOCK_SIZE, kVec, TargetType, InputType,
                                     true, true>
            <<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, lse_ptr, bs,
                num_classes, row_stride);
      } else if (stride_aligned) {
        CrossEntropyForwardKernelVec<BLOCK_SIZE, kVec, TargetType, InputType,
                                     false, true>
            <<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, lse_ptr, bs,
                num_classes, row_stride);
      } else {
        CrossEntropyForwardKernelVec<BLOCK_SIZE, kVec, TargetType, InputType,
                                     false, false>
            <<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                input_ptr, target_ptr, batched_loss_ptr, lse_ptr, bs,
                num_classes, row_stride);
      }
      return;
    }
  }
  CrossEntropyForwardKernel<BLOCK_SIZE, TargetType, InputType>
      <<<num_blocks, BLOCK_SIZE, 0, stream>>>(input_ptr, target_ptr,
                                              batched_loss_ptr, lse_ptr, bs,
                                              num_classes, row_stride);
}

template <int BLOCK_SIZE, typename TargetType, typename InputType,
          typename GradType>
__global__ void CrossEntropyBackwardKernel(
    const InputType *__restrict__ input_ptr,
    GradType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const GradType *__restrict__ output_grad_ptr, int64_t bs,
    int64_t num_classes, int64_t row_stride) {
  __shared__ OnlineSoftmax shared_buf[BLOCK_SIZE];
  __shared__ int64_t shared_target;
  __shared__ float shared_grad_out;

  const int tid = threadIdx.x;
  const float inv_bs = 1.0f / static_cast<float>(bs);

  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    if (tid == 0) {
      shared_target = static_cast<int64_t>(target_ptr[sample_idx]);
      shared_grad_out = Cast<float>(output_grad_ptr[0]);
    }
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;
    GradType *grad_row_ptr = input_grad_ptr + base;

    OnlineSoftmax state{kNegativeInfinity, 0.0f};
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
      state = UpdateOnlineSoftmaxScalar(
          state, Cast<float>(row_ptr[static_cast<size_t>(i)]));
    }
    BlockReduceOnlineSoftmax<BLOCK_SIZE>(state, shared_buf, tid);

    const float max_logit = shared_buf[0].max_val;
    const float sum_exp = shared_buf[0].sum_exp;
    const int64_t target_class = shared_target;
    const float target_sub = inv_bs * shared_grad_out;
    const float scale = (sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f) * target_sub;

    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
      const size_t offset = static_cast<size_t>(i);
      const float prob_grad =
          __expf(Cast<float>(row_ptr[offset]) - max_logit) * scale;
      grad_row_ptr[offset] = Cast<GradType>(
          (i == target_class) ? (prob_grad - target_sub) : prob_grad);
    }
    for (int64_t i = num_classes + tid; i < row_stride; i += BLOCK_SIZE) {
      grad_row_ptr[static_cast<size_t>(i)] = Cast<GradType>(0.0f);
    }
    __syncthreads();
  }
}

template <int BLOCK_SIZE, int kVec, typename TargetType, typename InputType,
          typename GradType>
__global__ void CrossEntropyBackwardKernelVec(
    const InputType *__restrict__ input_ptr,
    GradType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const GradType *__restrict__ output_grad_ptr, int64_t bs,
    int64_t num_classes, int64_t row_stride) {
  __shared__ OnlineSoftmax shared_buf[BLOCK_SIZE];
  __shared__ int64_t shared_target;
  __shared__ float shared_grad_out;

  const int tid = threadIdx.x;
  const int64_t num_vecs = num_classes / kVec;
  const int64_t tail_start = num_vecs * kVec;
  const float inv_bs = 1.0f / static_cast<float>(bs);

  for (int64_t sample_idx = blockIdx.x; sample_idx < bs;
       sample_idx += gridDim.x) {
    if (tid == 0) {
      shared_target = static_cast<int64_t>(target_ptr[sample_idx]);
      shared_grad_out = Cast<float>(output_grad_ptr[0]);
    }
    const size_t base =
        static_cast<size_t>(sample_idx) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;
    GradType *grad_row_ptr = input_grad_ptr + base;

    OnlineSoftmax state{kNegativeInfinity, 0.0f};
    for (int64_t vc = tid; vc < num_vecs; vc += BLOCK_SIZE) {
      float vals[kVec];
      LoadFloatVec<InputType, kVec>(row_ptr + static_cast<size_t>(vc) * kVec,
                                    vals);
      state = UpdateOnlineSoftmaxVec<kVec>(state, vals);
    }
    if (tid < num_classes - tail_start) {
      state = UpdateOnlineSoftmaxScalar(
          state, Cast<float>(row_ptr[static_cast<size_t>(tail_start + tid)]));
    }
    BlockReduceOnlineSoftmax<BLOCK_SIZE>(state, shared_buf, tid);

    const float max_logit = shared_buf[0].max_val;
    const float sum_exp = shared_buf[0].sum_exp;
    const int64_t target_class = shared_target;
    const float target_sub = inv_bs * shared_grad_out;
    const float scale = (sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f) * target_sub;

    for (int64_t vc = tid; vc < num_vecs; vc += BLOCK_SIZE) {
      const int64_t col_base = vc * kVec;
      const size_t offset = static_cast<size_t>(col_base);
      float vals[kVec];
      float grads[kVec];
      LoadFloatVec<InputType, kVec>(row_ptr + offset, vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float prob_grad = __expf(vals[i] - max_logit) * scale;
        grads[i] = (col_base + i == target_class) ? (prob_grad - target_sub)
                                                  : prob_grad;
      }
      StoreFloatVec<GradType, kVec>(grad_row_ptr + offset, grads);
    }
    if (tid < num_classes - tail_start) {
      const int64_t c = tail_start + tid;
      const size_t offset = static_cast<size_t>(c);
      const float prob_grad =
          __expf(Cast<float>(row_ptr[offset]) - max_logit) * scale;
      grad_row_ptr[offset] = Cast<GradType>(
          (c == target_class) ? (prob_grad - target_sub) : prob_grad);
    }
    for (int64_t c = num_classes + tid; c < row_stride; c += BLOCK_SIZE) {
      grad_row_ptr[static_cast<size_t>(c)] = Cast<GradType>(0.0f);
    }
    __syncthreads();
  }
}

template <int BLOCK_SIZE, typename TargetType, typename InputType,
          typename GradType>
void LaunchCrossEntropyBackwardBlock(const InputType *input_ptr,
                                     GradType *input_grad_ptr,
                                     const TargetType *target_ptr,
                                     const GradType *output_grad_ptr,
                                     int64_t bs, int64_t num_classes,
                                     int64_t row_stride, int num_blocks,
                                     cudaStream_t stream) {
  if constexpr (std::is_same_v<InputType, float> &&
                std::is_same_v<GradType, float>) {
    constexpr int kVec = 4;
    if (num_classes >= kVec && (row_stride % kVec) == 0 &&
        IsAligned16(input_ptr) && IsAligned16(input_grad_ptr)) {
      CrossEntropyBackwardKernelVec<BLOCK_SIZE, kVec, TargetType, InputType,
                                    GradType>
          <<<num_blocks, BLOCK_SIZE, 0, stream>>>(input_ptr, input_grad_ptr,
                                                  target_ptr, output_grad_ptr,
                                                  bs, num_classes, row_stride);
      return;
    }
  } else if constexpr ((std::is_same_v<InputType, __nv_bfloat16> ||
                        std::is_same_v<InputType, __half> ||
                        std::is_same_v<
                            InputType,
                            float>)&&(std::is_same_v<GradType, __nv_bfloat16> ||
                                      std::is_same_v<GradType, __half> ||
                                      std::is_same_v<GradType, float>)) {
    constexpr int kVec = 8;
    if (num_classes >= kVec && (row_stride % kVec) == 0 &&
        IsAligned16(input_ptr) && IsAligned16(input_grad_ptr)) {
      CrossEntropyBackwardKernelVec<BLOCK_SIZE, kVec, TargetType, InputType,
                                    GradType>
          <<<num_blocks, BLOCK_SIZE, 0, stream>>>(input_ptr, input_grad_ptr,
                                                  target_ptr, output_grad_ptr,
                                                  bs, num_classes, row_stride);
      return;
    }
  }
  CrossEntropyBackwardKernel<BLOCK_SIZE, TargetType, InputType, GradType>
      <<<num_blocks, BLOCK_SIZE, 0, stream>>>(input_ptr, input_grad_ptr,
                                              target_ptr, output_grad_ptr, bs,
                                              num_classes, row_stride);
}

template <typename TargetType, typename InputType, typename GradType>
void LaunchCrossEntropyBackward(const InputType *input_ptr,
                                GradType *input_grad_ptr,
                                const TargetType *target_ptr,
                                const GradType *output_grad_ptr, int64_t bs,
                                int64_t num_classes, int64_t row_stride,
                                cudaStream_t stream) {
  const int num_blocks =
      static_cast<int>(std::min<int64_t>(bs, kMaxCrossEntropyBlocks));
  if (num_classes >= kLargeVocabThreshold) {
    LaunchCrossEntropyBackwardBlock<kLargeBlockSize>(
        input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs, num_classes,
        row_stride, num_blocks, stream);
  } else {
    LaunchCrossEntropyBackwardBlock<kSmallBlockSize>(
        input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs, num_classes,
        row_stride, num_blocks, stream);
  }
}

template <int kVec, typename TargetType, typename InputType, typename GradType,
          typename OutGradType = GradType, bool kAlignedRows = true,
          bool kStrideAligned = true>
__global__ void CrossEntropyBackwardWithLSEVecKernel(
    const InputType *__restrict__ input_ptr,
    GradType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const float *__restrict__ lse_ptr,
    const OutGradType *__restrict__ output_grad_ptr, int64_t bs,
    int64_t num_classes, int64_t row_stride) {
  const float target_sub =
      Cast<float>(output_grad_ptr[0]) / static_cast<float>(bs);
  const int64_t stride_x = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t s = blockIdx.y; s < bs; s += gridDim.y) {
    const size_t base =
        static_cast<size_t>(s) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;
    GradType *grad_row_ptr = input_grad_ptr + base;
    const int64_t target_class = static_cast<int64_t>(target_ptr[s]);
    const float lse = lse_ptr[s];

    if constexpr (kAlignedRows) {
      const int64_t num_vecs = num_classes / kVec;
      for (int64_t vc =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           vc < num_vecs; vc += stride_x) {
        const int64_t col_base = vc * kVec;
        const size_t offset = static_cast<size_t>(col_base);
        float vals[kVec];
        LoadFloatVec<InputType, kVec>(row_ptr + offset, vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float prob_grad = __expf(vals[i] - lse) * target_sub;
          vals[i] = (col_base + i == target_class) ? (prob_grad - target_sub)
                                                   : prob_grad;
        }
        StoreFloatVec<GradType, kVec>(grad_row_ptr + offset, vals);
      }
    } else {
      const int64_t head =
          kStrideAligned
              ? 0
              : static_cast<int64_t>((static_cast<size_t>(kVec) -
                                      (base % static_cast<size_t>(kVec))) %
                                     static_cast<size_t>(kVec));
      const int64_t num_vecs = (num_classes - head) / kVec;
      const int64_t tail_start = head + num_vecs * kVec;
      if (blockIdx.x == 0) {
        const int64_t tid = static_cast<int64_t>(threadIdx.x);
        if constexpr (!kStrideAligned) {
          if (tid < head) {
            const size_t offset = static_cast<size_t>(tid);
            const float prob_grad =
                __expf(Cast<float>(row_ptr[offset]) - lse) * target_sub;
            grad_row_ptr[offset] = Cast<GradType>(
                (tid == target_class) ? (prob_grad - target_sub) : prob_grad);
          }
        }
        if (tid < num_classes - tail_start) {
          const int64_t c = tail_start + tid;
          const size_t offset = static_cast<size_t>(c);
          const float prob_grad =
              __expf(Cast<float>(row_ptr[offset]) - lse) * target_sub;
          grad_row_ptr[offset] = Cast<GradType>(
              (c == target_class) ? (prob_grad - target_sub) : prob_grad);
        }
      }
      for (int64_t vc =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           vc < num_vecs; vc += stride_x) {
        const int64_t col_base = head + vc * kVec;
        const size_t offset = static_cast<size_t>(col_base);
        float vals[kVec];
        LoadFloatVec<InputType, kVec>(row_ptr + offset, vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float prob_grad = __expf(vals[i] - lse) * target_sub;
          vals[i] = (col_base + i == target_class) ? (prob_grad - target_sub)
                                                   : prob_grad;
        }
        StoreFloatVec<GradType, kVec>(grad_row_ptr + offset, vals);
      }
    }
    if (blockIdx.x == 0 && row_stride > num_classes) {
      for (int64_t c = num_classes + static_cast<int64_t>(threadIdx.x);
           c < row_stride; c += blockDim.x) {
        grad_row_ptr[static_cast<size_t>(c)] = Cast<GradType>(0.0f);
      }
    }
  }
}

template <typename TargetType, typename InputType, typename GradType,
          typename OutGradType = GradType>
__global__ void CrossEntropyBackwardWithLSEScalarKernel(
    const InputType *__restrict__ input_ptr,
    GradType *__restrict__ input_grad_ptr,
    const TargetType *__restrict__ target_ptr,
    const float *__restrict__ lse_ptr,
    const OutGradType *__restrict__ output_grad_ptr, int64_t bs,
    int64_t num_classes, int64_t row_stride) {
  const float target_sub =
      Cast<float>(output_grad_ptr[0]) / static_cast<float>(bs);
  const int64_t stride_x = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t s = blockIdx.y; s < bs; s += gridDim.y) {
    const size_t base =
        static_cast<size_t>(s) * static_cast<size_t>(row_stride);
    const InputType *row_ptr = input_ptr + base;
    GradType *grad_row_ptr = input_grad_ptr + base;
    const int64_t target_class = static_cast<int64_t>(target_ptr[s]);
    const float lse = lse_ptr[s];

    for (int64_t c =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < row_stride; c += stride_x) {
      const size_t offset = static_cast<size_t>(c);
      if (c < num_classes) {
        const float prob_grad =
            __expf(Cast<float>(row_ptr[offset]) - lse) * target_sub;
        grad_row_ptr[offset] = Cast<GradType>(
            (c == target_class) ? (prob_grad - target_sub) : prob_grad);
      } else {
        grad_row_ptr[offset] = Cast<GradType>(0.0f);
      }
    }
  }
}

inline dim3 PickBackwardLseGrid(int64_t work_x, int64_t bs, int threads) {
  int64_t gx = std::min<int64_t>((work_x + threads - 1) / threads,
                                 kMaxCrossEntropyBlocks);
  const int64_t gy = std::min<int64_t>(bs, int64_t{1024});
  if (gy >= 256 && gx > 32) {
    gx = std::max<int64_t>(32, (gx + 3) / 4);
  }
  return dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
}

template <typename TargetType, typename InputType, typename GradType,
          typename OutGradType = GradType>
void LaunchCrossEntropyBackwardWithLSE(
    const InputType *input_ptr, GradType *input_grad_ptr,
    const TargetType *target_ptr, const float *lse_ptr,
    const OutGradType *output_grad_ptr, int64_t bs, int64_t num_classes,
    int64_t row_stride, cudaStream_t stream) {
  constexpr int kThreads = kSmallBlockSize;
  constexpr bool kInVec = std::is_same_v<InputType, __nv_bfloat16> ||
                          std::is_same_v<InputType, __half> ||
                          std::is_same_v<InputType, float>;
  constexpr bool kGradVec = std::is_same_v<GradType, __nv_bfloat16> ||
                            std::is_same_v<GradType, __half> ||
                            std::is_same_v<GradType, float>;
  if constexpr (kInVec && kGradVec) {
    constexpr int kVec =
        (sizeof(InputType) == 2 && sizeof(GradType) == 2) ? 8 : 4;
    if (num_classes >= kVec &&
        IsAlignedTo<AlignedVec<InputType, kVec>>(input_ptr) &&
        IsAlignedTo<AlignedVec<GradType, kVec>>(input_grad_ptr)) {
      const dim3 grid = PickBackwardLseGrid(num_classes / kVec, bs, kThreads);
      const bool stride_aligned = (row_stride % kVec) == 0;
      if (stride_aligned && (num_classes % kVec) == 0) {
        CrossEntropyBackwardWithLSEVecKernel<kVec, TargetType, InputType,
                                             GradType, OutGradType, true, true>
            <<<grid, kThreads, 0, stream>>>(
                input_ptr, input_grad_ptr, target_ptr, lse_ptr, output_grad_ptr,
                bs, num_classes, row_stride);
      } else if (stride_aligned) {
        CrossEntropyBackwardWithLSEVecKernel<kVec, TargetType, InputType,
                                             GradType, OutGradType, false, true>
            <<<grid, kThreads, 0, stream>>>(
                input_ptr, input_grad_ptr, target_ptr, lse_ptr, output_grad_ptr,
                bs, num_classes, row_stride);
      } else {
        CrossEntropyBackwardWithLSEVecKernel<
            kVec, TargetType, InputType, GradType, OutGradType, false, false>
            <<<grid, kThreads, 0, stream>>>(
                input_ptr, input_grad_ptr, target_ptr, lse_ptr, output_grad_ptr,
                bs, num_classes, row_stride);
      }
      return;
    }
  }
  const dim3 grid = PickBackwardLseGrid(row_stride, bs, kThreads);
  CrossEntropyBackwardWithLSEScalarKernel<TargetType, InputType, GradType,
                                          OutGradType>
      <<<grid, kThreads, 0, stream>>>(input_ptr, input_grad_ptr, target_ptr,
                                      lse_ptr, output_grad_ptr, bs, num_classes,
                                      row_stride);
}

}  // namespace

namespace {

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CrossEntropyForwardImpl(const std::shared_ptr<Tensor> &input,
                        const std::shared_ptr<Tensor> &target,
                        DataType out_dtype, bool return_lse,
                        const char *op_name) {
  CHECK(out_dtype == input->Dtype() || out_dtype == DataType::kFLOAT32);
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();

  auto loss = std::make_shared<Tensor>(std::vector<int64_t>{}, out_dtype,
                                       input->GetDevice());
  std::shared_ptr<Tensor> logsumexp;
  if (return_lse) {
    logsumexp = std::make_shared<Tensor>(
        std::vector<int64_t>{bs}, DataType::kFLOAT32, input->GetDevice());
  }
  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (bs == 0 || num_classes == 0) {
    loss->Fill(kQuietNaN);
    if (logsumexp && bs > 0) {
      logsumexp->Fill(kQuietNaN);
    }
    return {loss, logsumexp};
  }

  auto input_prep = PrepareRowStrided2D(input, bs, num_classes, op_name);
  const auto &input_contig = input_prep.tensor;
  const int64_t row_stride = input_prep.row_stride;
  auto target_contig =
      target->IsContiguous()
          ? target
          : target->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);

  auto batched_output = std::make_shared<Tensor>(
      std::vector<int64_t>{bs}, DataType::kFLOAT32, input->GetDevice());
  float *lse_ptr =
      logsumexp ? static_cast<float *>(logsumexp->DataPtr()) : nullptr;
  const int num_blocks =
      static_cast<int>(std::min<int64_t>(bs, kMaxCrossEntropyBlocks));

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target_contig->Dtype(), input_contig->Dtype()},
      [=]<typename Ttarget, typename Tinput>() {
        const Ttarget *target_ptr =
            static_cast<const Ttarget *>(target_contig->DataPtr());
        const Tinput *input_ptr =
            static_cast<const Tinput *>(input_contig->DataPtr());
        float *batched_loss_ptr =
            static_cast<float *>(batched_output->DataPtr());

        if (num_classes >= kLargeVocabThreshold) {
          LaunchCrossEntropyForwardBlock<kLargeBlockSize>(
              input_ptr, target_ptr, batched_loss_ptr, lse_ptr, bs, num_classes,
              row_stride, num_blocks, cuda_stream);
        } else {
          LaunchCrossEntropyForwardBlock<kSmallBlockSize>(
              input_ptr, target_ptr, batched_loss_ptr, lse_ptr, bs, num_classes,
              row_stride, num_blocks, cuda_stream);
        }
        if (out_dtype == DataType::kFLOAT32) {
          CrossEntropyMeanKernel<kSmallBlockSize, float>
              <<<1, kSmallBlockSize, 0, cuda_stream>>>(
                  batched_loss_ptr, static_cast<float *>(loss->DataPtr()), bs);
        } else {
          CrossEntropyMeanKernel<kSmallBlockSize, Tinput>
              <<<1, kSmallBlockSize, 0, cuda_stream>>>(
                  batched_loss_ptr, static_cast<Tinput *>(loss->DataPtr()), bs);
        }
      },
      op_name);

  return {loss, logsumexp};
}

}  // namespace

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  return CrossEntropyForwardImpl(input, target, input->Dtype(), false,
                                 "CrossEntropyForward")
      .first;
}

std::shared_ptr<Tensor> CrossEntropyForwardFP32Out(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  return CrossEntropyForwardImpl(input, target, DataType::kFLOAT32, false,
                                 "CrossEntropyForwardFP32Out")
      .first;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CrossEntropyForwardWithLSE(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &target) {
  return CrossEntropyForwardImpl(input, target, input->Dtype(), true,
                                 "CrossEntropyForwardWithLSE");
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CrossEntropyForwardFP32OutWithLSE(const std::shared_ptr<Tensor> &input,
                                  const std::shared_ptr<Tensor> &target) {
  return CrossEntropyForwardImpl(input, target, DataType::kFLOAT32, true,
                                 "CrossEntropyForwardFP32OutWithLSE");
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();

  CHECK_EQ(grad_output->Dims().size(), 0);
  if (bs == 0 || num_classes == 0) {
    return std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                    grad_output->GetDevice());
  }

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto input_prep =
      PrepareRowStrided2D(input, bs, num_classes, "CrossEntropyBackward");
  const auto &input_contig = input_prep.tensor;
  int64_t row_stride = input_prep.row_stride;
  auto target_contig =
      target->IsContiguous()
          ? target
          : target->EnsureContiguous("CrossEntropyBackward",
                                     FallbackReason::kUnadaptedOp);
  auto grad_output_contig =
      grad_output->IsContiguous()
          ? grad_output
          : grad_output->EnsureContiguous("CrossEntropyBackward",
                                          FallbackReason::kUnadaptedOp);

  const DataType input_dtype = input_contig->Dtype();
  const DataType grad_dtype = grad_output_contig->Dtype();
  auto grad_input =
      AllocatePaddedGrad(input_dims, bs, row_stride, input_prep.is_padded,
                         grad_dtype, grad_output->GetDevice());

  if (input_dtype == DataType::kBFLOAT16 && grad_dtype == DataType::kFLOAT32) {
    core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
        target_contig->Dtype(),
        [=]<typename Ttarget>() {
          LaunchCrossEntropyBackward(
              static_cast<const __nv_bfloat16 *>(input_contig->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()),
              static_cast<const Ttarget *>(target_contig->DataPtr()),
              static_cast<const float *>(grad_output_contig->DataPtr()), bs,
              num_classes, row_stride, cuda_stream);
        },
        "CUDA CrossEntropyBackward");
    return grad_input;
  }

  if (input_dtype == DataType::kFLOAT16 && grad_dtype == DataType::kFLOAT32) {
    core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
        target_contig->Dtype(),
        [=]<typename Ttarget>() {
          LaunchCrossEntropyBackward(
              static_cast<const __half *>(input_contig->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()),
              static_cast<const Ttarget *>(target_contig->DataPtr()),
              static_cast<const float *>(grad_output_contig->DataPtr()), bs,
              num_classes, row_stride, cuda_stream);
        },
        "CUDA CrossEntropyBackward");
    return grad_input;
  }

  std::shared_ptr<Tensor> input_for_kernel = input_contig;
  if (input_dtype != grad_dtype) {
    input_for_kernel = std::make_shared<Tensor>(input_contig->To(grad_dtype));
    row_stride = num_classes;
    grad_input = std::make_shared<Tensor>(input_dims, grad_dtype,
                                          grad_output->GetDevice());
  }

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target_contig->Dtype(), grad_dtype},
      [=]<typename Ttarget, typename Tgrad>() {
        LaunchCrossEntropyBackward(
            static_cast<const Tgrad *>(input_for_kernel->DataPtr()),
            static_cast<Tgrad *>(grad_input->DataPtr()),
            static_cast<const Ttarget *>(target_contig->DataPtr()),
            static_cast<const Tgrad *>(grad_output_contig->DataPtr()), bs,
            num_classes, row_stride, cuda_stream);
      },
      "CUDA CrossEntropyBackward");

  return grad_input;
}

std::shared_ptr<Tensor> CrossEntropyBackwardWithLSE(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &logsumexp,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();

  CHECK_EQ(grad_output->Dims().size(), 0);
  CHECK_EQ(static_cast<int64_t>(logsumexp->NumElements()), bs);
  CHECK(logsumexp->Dtype() == DataType::kFLOAT32);
  if (bs == 0 || num_classes == 0) {
    return std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                    grad_output->GetDevice());
  }

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto input_prep = PrepareRowStrided2D(input, bs, num_classes,
                                        "CrossEntropyBackwardWithLSE");
  const auto &input_contig = input_prep.tensor;
  int64_t row_stride = input_prep.row_stride;
  auto target_contig =
      target->IsContiguous()
          ? target
          : target->EnsureContiguous("CrossEntropyBackwardWithLSE",
                                     FallbackReason::kUnadaptedOp);
  auto lse_contig =
      logsumexp->IsContiguous()
          ? logsumexp
          : logsumexp->EnsureContiguous("CrossEntropyBackwardWithLSE",
                                        FallbackReason::kUnadaptedOp);
  auto grad_output_contig =
      grad_output->IsContiguous()
          ? grad_output
          : grad_output->EnsureContiguous("CrossEntropyBackwardWithLSE",
                                          FallbackReason::kUnadaptedOp);

  const float *lse_ptr = static_cast<const float *>(lse_contig->DataPtr());
  const DataType input_dtype = input_contig->Dtype();
  const DataType grad_dtype = grad_output_contig->Dtype();
  auto grad_input =
      AllocatePaddedGrad(input_dims, bs, row_stride, input_prep.is_padded,
                         grad_dtype, grad_output->GetDevice());

  if (input_dtype == DataType::kBFLOAT16 && grad_dtype == DataType::kFLOAT32) {
    core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
        target_contig->Dtype(),
        [=]<typename Ttarget>() {
          LaunchCrossEntropyBackwardWithLSE(
              static_cast<const __nv_bfloat16 *>(input_contig->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()),
              static_cast<const Ttarget *>(target_contig->DataPtr()), lse_ptr,
              static_cast<const float *>(grad_output_contig->DataPtr()), bs,
              num_classes, row_stride, cuda_stream);
        },
        "CUDA CrossEntropyBackwardWithLSE");
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }

  if (input_dtype == DataType::kFLOAT16 && grad_dtype == DataType::kFLOAT32) {
    core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
        target_contig->Dtype(),
        [=]<typename Ttarget>() {
          LaunchCrossEntropyBackwardWithLSE(
              static_cast<const __half *>(input_contig->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()),
              static_cast<const Ttarget *>(target_contig->DataPtr()), lse_ptr,
              static_cast<const float *>(grad_output_contig->DataPtr()), bs,
              num_classes, row_stride, cuda_stream);
        },
        "CUDA CrossEntropyBackwardWithLSE");
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }

  std::shared_ptr<Tensor> input_for_kernel = input_contig;
  if (input_dtype != grad_dtype) {
    input_for_kernel = std::make_shared<Tensor>(input_contig->To(grad_dtype));
    row_stride = num_classes;
    grad_input = std::make_shared<Tensor>(input_dims, grad_dtype,
                                          grad_output->GetDevice());
  }

  core::cuda::DispatchCudaFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {target_contig->Dtype(), grad_dtype},
      [=]<typename Ttarget, typename Tgrad>() {
        LaunchCrossEntropyBackwardWithLSE(
            static_cast<const Tgrad *>(input_for_kernel->DataPtr()),
            static_cast<Tgrad *>(grad_input->DataPtr()),
            static_cast<const Ttarget *>(target_contig->DataPtr()), lse_ptr,
            static_cast<const Tgrad *>(grad_output_contig->DataPtr()), bs,
            num_classes, row_stride, cuda_stream);
      },
      "CUDA CrossEntropyBackwardWithLSE");
  CUDA_CHECK(cudaGetLastError());

  return grad_input;
}

std::shared_ptr<Tensor> CrossEntropyBackwardWithLSEWithDtype(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &logsumexp,
    const std::shared_ptr<Tensor> &grad_output, DataType out_dtype) {
  if (out_dtype == grad_output->Dtype()) {
    return CrossEntropyBackwardWithLSE(input, target, logsumexp, grad_output);
  }
  const DataType input_dtype = input->Dtype();
  const DataType grad_dtype = grad_output->Dtype();
  const bool fast_in =
      (input_dtype == DataType::kBFLOAT16 ||
       input_dtype == DataType::kFLOAT16 || input_dtype == DataType::kFLOAT32);
  const bool fast_out =
      (out_dtype == DataType::kBFLOAT16 || out_dtype == DataType::kFLOAT16);
  if (grad_dtype != DataType::kFLOAT32 || !fast_in || !fast_out) {
    auto tmp =
        CrossEntropyBackwardWithLSE(input, target, logsumexp, grad_output);
    return std::make_shared<Tensor>(tmp->To(out_dtype));
  }

  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_EQ(grad_output->Dims().size(), 0);
  CHECK_EQ(static_cast<int64_t>(logsumexp->NumElements()), bs);
  CHECK(logsumexp->Dtype() == DataType::kFLOAT32);
  if (bs == 0 || num_classes == 0) {
    return std::make_shared<Tensor>(input_dims, out_dtype,
                                    grad_output->GetDevice());
  }

  auto device = target->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  auto input_prep = PrepareRowStrided2D(input, bs, num_classes,
                                        "CrossEntropyBackwardWithLSEWithDtype");
  const auto &input_contig = input_prep.tensor;
  const int64_t row_stride = input_prep.row_stride;
  auto grad_input =
      AllocatePaddedGrad(input_dims, bs, row_stride, input_prep.is_padded,
                         out_dtype, grad_output->GetDevice());
  auto target_contig =
      target->IsContiguous()
          ? target
          : target->EnsureContiguous("CrossEntropyBackwardWithLSEWithDtype",
                                     FallbackReason::kUnadaptedOp);
  auto lse_contig =
      logsumexp->IsContiguous()
          ? logsumexp
          : logsumexp->EnsureContiguous("CrossEntropyBackwardWithLSEWithDtype",
                                        FallbackReason::kUnadaptedOp);
  auto grad_output_contig = grad_output->IsContiguous()
                                ? grad_output
                                : grad_output->EnsureContiguous(
                                      "CrossEntropyBackwardWithLSEWithDtype",
                                      FallbackReason::kUnadaptedOp);
  const float *lse_ptr = static_cast<const float *>(lse_contig->DataPtr());
  const float *go_ptr =
      static_cast<const float *>(grad_output_contig->DataPtr());

  auto launch = [&]<typename TIn, typename TOut>() {
    core::cuda::DispatchCudaFunc<DataType::kUINT8, DataType::kINT64>(
        target_contig->Dtype(),
        [=]<typename Ttarget>() {
          LaunchCrossEntropyBackwardWithLSE(
              static_cast<const TIn *>(input_contig->DataPtr()),
              static_cast<TOut *>(grad_input->DataPtr()),
              static_cast<const Ttarget *>(target_contig->DataPtr()), lse_ptr,
              go_ptr, bs, num_classes, row_stride, cuda_stream);
        },
        "CUDA CrossEntropyBackwardWithLSEWithDtype");
  };
  if (input_dtype == DataType::kBFLOAT16 && out_dtype == DataType::kBFLOAT16) {
    launch.template operator()<__nv_bfloat16, __nv_bfloat16>();
  } else if (input_dtype == DataType::kFLOAT16 &&
             out_dtype == DataType::kFLOAT16) {
    launch.template operator()<__half, __half>();
  } else if (input_dtype == DataType::kFLOAT32 &&
             out_dtype == DataType::kBFLOAT16) {
    launch.template operator()<float, __nv_bfloat16>();
  } else if (input_dtype == DataType::kFLOAT32 &&
             out_dtype == DataType::kFLOAT16) {
    launch.template operator()<float, __half>();
  } else if (input_dtype == DataType::kBFLOAT16 &&
             out_dtype == DataType::kFLOAT16) {
    launch.template operator()<__nv_bfloat16, __half>();
  } else {
    launch.template operator()<__half, __nv_bfloat16>();
  }
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForwardFP32Out)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForwardWithLSE)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyForwardFP32OutWithLSE)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackwardWithLSE)
REGISTER_CUDA_CROSS_ENTROPY_KERNEL(CrossEntropyBackwardWithLSEWithDtype)

#undef REGISTER_CUDA_CROSS_ENTROPY_KERNEL
