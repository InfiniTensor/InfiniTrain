#include <type_traits>

#include <cub/cub.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"
#include "infini_train/src/kernels/reduction_shape.h"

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

// Generic reduction kernel
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t N,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op,
                                    StrideLayout layout) {
  using Acc =
      std::conditional_t<std::is_same_v<ReduceFunc, CubSumOp> &&
                             std::is_same_v<FinalizeOp, IdentityFinalize<T>> &&
                             sizeof(T) < sizeof(float),
                         float, T>;
  using BlockReduce = cub::BlockReduce<Acc, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  const int64_t batch = idx / W;
  const int64_t column = idx % W;

  Acc acc = CubOp<Acc, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int64_t input_idx = (batch * H + h) * W + column;
    acc = CubOp<Acc, ReduceFunc>::Reduce(
        acc, common::cuda::Cast<Acc>(input[layout.Offset(input_idx)]));
  }

  Acc reduced =
      BlockReduce(temp_storage).Reduce(acc, CubOp<Acc, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(common::cuda::Cast<T>(reduced), H);
  }
}

template <typename T>
__global__ void ShortSumKernel(const T *input, T *output, int64_t count,
                               int64_t width, int64_t inner,
                               StrideLayout layout) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int64_t start = index / inner * width * inner + index % inner;
  using Acc = std::conditional_t<sizeof(T) < sizeof(float), float, T>;
  Acc sum = Acc(0);
  for (int64_t repeat = 0; repeat < width; ++repeat)
    sum +=
        common::cuda::Cast<Acc>(input[layout.Offset(start + repeat * inner)]);
  output[index] = common::cuda::Cast<T>(sum);
}

// Unified backward kernel for Mean, Sum, Max, and Min
template <typename T>
__global__ void GenericReduceBackwardKernel(T *grad_input, const T *grad_output,
                                            const T *input, const T *reduced,
                                            int64_t N, int64_t H, int64_t W,
                                            bool is_mean, bool is_masked) {
  const int64_t idx = ReductionIndex(blockIdx.x, blockDim.x, threadIdx.x);
  if (idx >= N * H * W) {
    return;
  }

  const int64_t batch = idx / (H * W);
  const int64_t column = idx % W;
  const int64_t reduced_idx = batch * W + column;

  if (is_masked) {
    T selected = reduced[reduced_idx];
    T value = input[idx];
    grad_input[idx] = (value == selected) ? grad_output[reduced_idx] : T(0);
  } else {
    grad_input[idx] = grad_output[reduced_idx];
    if (is_mean) {
      T H_casted;
      // TODO(lzm): directly use Cast<T> when (half and nv_bfloat16) <->
      // (integral types) is supported
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
        H_casted = common::cuda::Cast<T>(static_cast<float>(H));
      } else {
        H_casted = common::cuda::Cast<T>(H);
      }
      grad_input[idx] /= H_casted;
    }
  }
}
}  // namespace

// Common forward implementation for reduce ops
template <typename ReduceFunc, template <typename> class FinalizeOp>
std::shared_ptr<Tensor> ReduceOpForward(const std::shared_ptr<Tensor> &input,
                                        const int64_t dim,
                                        const bool keep_dim) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, input_dims.size());

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  const auto shape = ReductionExtents(input_dims, actual_dim);
  const int64_t count = shape.outer * shape.inner;
  auto dtype = input->Dtype();
  constexpr int BLOCK_SIZE = 256;
  const bool short_sum =
      std::is_same_v<ReduceFunc, CubSumOp> &&
      std::is_same_v<FinalizeOp<float>, IdentityFinalize<float>> &&
      shape.width > 0 && shape.width <= 16;
  const int num_blocks =
      count ? ReductionBlocks(count, short_sum ? BLOCK_SIZE : 1) : 0;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
  if (!count) return output;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (short_sum) {
          ShortSumKernel<<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), count, shape.width,
              shape.inner, LayoutOf(input));
          return;
        }
        GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
            <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), shape.outer, shape.width,
                shape.inner, FinalizeOp<T>{}, LayoutOf(input));
      },
      "CUDA ReductionForward");
  return output;
}

// Common backward implementation for reduce ops
std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim, bool keep_dim,
    bool is_mean, bool is_masked) {
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, input_dims.size());

  const auto shape = ReductionExtents(input_dims, actual_dim);
  const int64_t count = shape.outer * shape.inner * shape.width;
  constexpr int threads_per_block = 256;
  const int num_blocks = count ? ReductionBlocks(count, threads_per_block) : 0;
  auto dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  if (!count) return grad_input;

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        // The backward kernel assigns every grad_input element on all reduction
        // branches; no Fill is needed.
        GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                      cuda_stream>>>(
            static_cast<T *>(grad_input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            input ? static_cast<const T *>(input->DataPtr()) : nullptr,
            reduced ? static_cast<const T *>(reduced->DataPtr()) : nullptr,
            shape.outer, shape.width, shape.inner, is_mean, is_masked);
      },
      "CUDA ReductionBackward");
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
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, SumForward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxForward)
REGISTER_CUDA_REDUCTION_KERNEL(MinForward)
REGISTER_CUDA_REDUCTION_KERNEL(MeanBackward)
REGISTER_CUDA_REDUCTION_KERNEL(SumBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CUDA_REDUCTION_KERNEL
