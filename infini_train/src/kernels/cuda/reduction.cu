#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/cub.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/reduction_shape.h"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
__host__ __device__ constexpr float kInfinity =
    std::numeric_limits<float>::infinity();
}  // namespace

namespace {
// Reduction operators
template <typename T, typename ReduceFunc>
struct CubOp;

template <typename T>
struct CubOp<T, CubSumOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(0); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Add<T>(a, b); }
  __device__ static CubSumOp Op() { return CubSumOp(); }
};

template <typename T>
struct CubOp<T, CubMaxOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(-kInfinity); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Max<T>(a, b); }
  __device__ static CubMaxOp Op() { return CubMaxOp(); }
};

template <typename T>
struct CubOp<T, CubMinOp> {
  __device__ static T Init() { return common::cuda::Cast<T>(kInfinity); }
  __device__ static T Reduce(T a, T b) { return common::cuda::Min<T>(a, b); }
  __device__ static CubMinOp Op() { return CubMinOp(); }
};

// Finalization strategies
template <typename T>
struct MeanFinalize {
  __device__ __forceinline__ T operator()(T sum, int64_t count) const {
    return common::cuda::Div(sum, common::cuda::Cast<T>(count));
  }
};

template <typename T>
struct IdentityFinalize {
  __device__ __forceinline__ T operator()(T val, int64_t) const { return val; }
};

__device__ int64_t SegmentStart(int64_t index, int64_t H, int64_t W) {
  if (W == 1) {
    return index * H;
  }
  return index < W ? index : index + (index / W) * (H - 1) * W;
}

// Each warp handles eight adjacent outputs. Reproduce the original
// 256-lane CUB sum. Each logical lane visits h, h+256, ... before
// adjacent pairs are folded and warp totals are added in order.
constexpr int kCols = 8;
template <typename FinalizeOp>
__global__ void ColumnSumKernel(const float *input, float *output,
                                int64_t count, int64_t H, int64_t W,
                                FinalizeOp finalize, StridedLayout source,
                                int64_t step) {
  const int lane = threadIdx.x % 32;
  const int row = (lane / kCols) * 8;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x / 32 * kCols;
  const int64_t first =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32 *
      kCols;
  for (int64_t tile = first; tile < count; tile += stride) {
    const int64_t index = tile + lane % kCols;
    const bool valid = index < count;
    const int64_t base = valid ? source.Offset(SegmentStart(index, H, W)) : 0;
    float sum = 0.f;
    for (int start = 0; start < 256 && start < H; start += 32) {
      float values[8]{};
      if (valid) {
#pragma unroll 1
        for (int64_t group = start + row; group < H; group += 256) {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int64_t h = group + i;
            if (h < H) {
              values[i] += input[base + h * step];
            }
          }
        }
      }
#pragma unroll
      for (int gap = 1; gap < 8; gap *= 2) {
#pragma unroll
        for (int j = 0; j < 8; j += 2 * gap) {
          values[j] += values[j + gap];
        }
      }
      float part = values[0];
      part += __shfl_down_sync(0xffffffffu, part, 8);
      part += __shfl_down_sync(0xffffffffu, part, 16);
      sum += part;
    }
    if (lane < kCols && valid) {
      output[index] = finalize(sum, H);
    }
  }
}

// Each block visits the same 256 logical reduction lanes for every layout.
// Decode the base once. The reduced dimension then has a constant stride.
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t count,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op,
                                    StridedLayout source, int64_t step) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  for (int64_t idx = blockIdx.x; idx < count; idx += gridDim.x) {
    const int64_t logical = SegmentStart(idx, H, W);
    const int64_t base = source.Offset(logical);
    T acc = CubOp<T, ReduceFunc>::Init();
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
      acc = CubOp<T, ReduceFunc>::Reduce(acc, input[base + h * step]);
    }
    T reduced =
        BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());
    if (!threadIdx.x) {
      output[idx] = finalize_op(reduced, H);
    }
    if (idx + gridDim.x < count) {
      __syncthreads();
    }
  }
}

// A view passed as an adjoint need not share the saved input's layout.
template <typename T>
__global__ void GenericReduceBackwardKernel(
    T *grad_input, const T *grad_output, const T *input, const T *reduced,
    int64_t count, int64_t H, int64_t W, bool is_mean, StridedLayout gradient,
    StridedLayout source, StridedLayout result) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += stride) {
    const int64_t k =
        W == 1 ? idx / H
               : (idx < (H * W) ? idx % W : (idx / (H * W)) * W + idx % W);
    T value = grad_output[gradient.Offset(k)];
    if (input) {
      value =
          input[source.Offset(idx)] == reduced[result.Offset(k)] ? value : T(0);
    } else if (is_mean) {
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
        value /= common::cuda::Cast<T>(static_cast<float>(H));
      } else {
        value /= common::cuda::Cast<T>(H);
      }
    }
    grad_input[idx] = value;
  }
}
}  // namespace

template <typename ReduceFunc, template <typename> class FinalizeOp>
std::shared_ptr<Tensor> ReduceOpForward(const std::shared_ptr<Tensor> &input,
                                        const int64_t dim,
                                        const bool keep_dim) {
  const auto &dims = input->Dims();
  const auto shape = GetReductionShape(dims, dim, keep_dim);
  const int64_t N = shape.outer, H = shape.length, W = shape.inner;
  if constexpr (!std::is_same_v<ReduceFunc, CubSumOp>) {
    CHECK(N == 0 || W == 0 || H > 0)
        << "Max/Min reduction over empty dimension is undefined";
  }
  auto dtype = input->Dtype();
  CHECK(IsFloatingPointDType(dtype));
  auto output =
      std::make_shared<Tensor>(shape.output_dims, dtype, input->GetDevice());
  if (N == 0 || W == 0) {
    return output;
  }
  if (H == 0) {
    constexpr bool mean =
        std::is_same_v<FinalizeOp<float>, MeanFinalize<float>>;
    output->Fill(mean ? std::numeric_limits<float>::quiet_NaN() : 0.f);
    return output;
  }
  const int64_t step =
      dims.empty() ? 1 : input->Strides()[layout::WrapDim(dim, dims.size())];
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>(N * W, 65535));
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *x = static_cast<const T *>(input->DataPtr());
        auto *y = static_cast<T *>(output->DataPtr());
        const auto source = DescribeLayout(input);
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<ReduceFunc, CubSumOp>) {
          // Keep long, contiguous reductions on one CTA per segment.
          if ((H <= 256 && N * W >= 128) || (step >= 8 && N * W >= 2048)) {
            constexpr int kOutputs = kThreads / 32 * kCols;
            const int grid = static_cast<int>(
                std::min<int64_t>(1 + (N * W - 1) / kOutputs, 65535));
            ColumnSumKernel<<<grid, kThreads, 0, cuda_stream>>>(
                x, y, N * W, H, W, FinalizeOp<T>{}, source, step);
            return;
          }
        }
        GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, kThreads>
            <<<blocks, kThreads, 0, cuda_stream>>>(
                x, y, N * W, H, W, FinalizeOp<T>{}, source, step);
      },
      "CUDA ReductionForward");
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim, bool keep_dim,
    bool is_mean, bool is_masked) {
  const auto shape = GetReductionShape(input_dims, dim, keep_dim);
  const int64_t N = shape.outer, H = shape.length, W = shape.inner;
  CHECK(grad_output->Dims() == shape.output_dims)
      << "reduction gradient shape mismatch";
  CHECK(!is_masked ||
        (input && reduced && reduced->Dims() == shape.output_dims))
      << "reduction mask shape mismatch";
  const auto dtype = grad_output->Dtype();
  if (is_masked) {
    CHECK(input->Dtype() == dtype && reduced->Dtype() == dtype);
    CHECK(input->GetDevice() == grad_output->GetDevice() &&
          reduced->GetDevice() == grad_output->GetDevice());
  }
  CHECK(IsFloatingPointDType(dtype));
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());
  if (N == 0 || H == 0 || W == 0) {
    return grad_input;
  }
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(
      std::min<int64_t>(1 + (N * H * W - 1) / kThreads, 65535));
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        GenericReduceBackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<T *>(grad_input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            input ? static_cast<const T *>(input->DataPtr()) : nullptr,
            reduced ? static_cast<const T *>(reduced->DataPtr()) : nullptr,
            N * H * W, H, W, is_mean, DescribeLayout(grad_output),
            DescribeLayout(input), DescribeLayout(reduced));
      },
      "CUDA ReductionBackward");
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubSumOp, MeanFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubSumOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubMaxOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward<CubMinOp, IdentityFinalize>(input, dim, keep_dim);
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::vector<int64_t> &input_dims,
                                     const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, nullptr, nullptr, input_dims, dim,
                          keep_dim, true, false);
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::vector<int64_t> &input_dims,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, nullptr, nullptr, input_dims, dim,
                          keep_dim, false, false);
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, input, reduced, input->Dims(), dim,
                          keep_dim, false, true);
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackward(grad_output, input, reduced, input->Dims(), dim,
                          keep_dim, false, true);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_REDUCTION_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_REDUCTION_KERNEL(MeanForward)
REGISTER_CUDA_REDUCTION_KERNEL(SumForward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxForward)
REGISTER_CUDA_REDUCTION_KERNEL(MinForward)
REGISTER_CUDA_REDUCTION_KERNEL(MeanBackward)
REGISTER_CUDA_REDUCTION_KERNEL(SumBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CUDA_REDUCTION_KERNEL
