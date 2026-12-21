#include <type_traits>

#include <cub/cub.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/output.h"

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
template <typename T, typename Acc, typename ReduceFunc, typename FinalizeOp,
          int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t N,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<Acc, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  int idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  int n = idx / W;
  int w = idx % W;

  Acc acc = CubOp<Acc, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int input_idx = (n * H + h) * W + w;
    acc = CubOp<Acc, ReduceFunc>::Reduce(
        acc, common::cuda::Cast<Acc>(input[input_idx]));
  }

  Acc reduced =
      BlockReduce(temp_storage).Reduce(acc, CubOp<Acc, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = common::cuda::Cast<T>(finalize_op(reduced, H));
  }
}

// Unified backward kernel for Mean, Sum, Max, and Min
template <typename T>
__global__ void GenericReduceBackwardKernel(T *grad_input, const T *grad_output,
                                            const T *input, const T *reduced,
                                            int64_t N, int64_t H, int64_t W,
                                            bool is_mean, bool is_masked,
                                            bool shared) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H * W) {
    return;
  }

  int n = idx / (H * W);
  int hw = idx % (H * W);
  int w = hw % W;

  int reduced_idx = n * W + w;

  if (is_masked) {
    T selected = reduced[reduced_idx];
    T value = input[idx];
    grad_input[idx] = (value == selected) ? grad_output[reduced_idx] : T(0);
  } else {
    grad_input[idx] = grad_output[reduced_idx];
    if (is_mean) {
      if constexpr (sizeof(T) < sizeof(float)) {
        if (shared) {
          grad_input[idx] = common::cuda::Cast<T>(
              common::cuda::Cast<float>(grad_output[reduced_idx]) /
              static_cast<float>(H));
        } else {
          grad_input[idx] /= common::cuda::Cast<T>(static_cast<float>(H));
        }
      } else {
        grad_input[idx] /= static_cast<T>(H);
      }
    }
  }
}
}  // namespace

// Common forward implementation for reduce ops
template <typename ReduceFunc, template <typename> class FinalizeOp,
          bool Widen = false>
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

  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1,
                      std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W = std::accumulate(input_dims.begin() + actual_dim + 1,
                              input_dims.end(), 1, std::multiplies<int64_t>());

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = N * W;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto input_read = ReadDense(input.get());
        WriteOutput(*output, [&](void *ptr) {
          auto launch = [&]<typename Acc>() {
            GenericReduceKernel<T, Acc, ReduceFunc, FinalizeOp<Acc>, BLOCK_SIZE>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    static_cast<const T *>(input_read.data),
                    static_cast<T *>(ptr), N, H, W, FinalizeOp<Acc>{});
          };
          if constexpr (sizeof(T) < sizeof(float) &&
                        std::is_same_v<ReduceFunc, CubSumOp>) {
            if (CurrentLayoutOptions().shared_views) {
              launch.template operator()<float>();
              return;
            }
          }
          if constexpr (Widen && std::is_same_v<T, float>)
            launch.template operator()<double>();
          else
            launch.template operator()<T>();
        });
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

  auto dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1,
                      std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W = std::accumulate(input_dims.begin() + actual_dim + 1,
                              input_dims.end(), 1, std::multiplies<int64_t>());

  int threads_per_block = 256;
  int num_blocks = (N * H * W + threads_per_block - 1) / threads_per_block;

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
        const auto grad_output_read = ReadDense(grad_output.get());
        const auto input_read = ReadDense(input.get());
        const auto reduced_read = ReadDense(reduced.get());
        WriteOutput(*grad_input, [&](void *ptr) {
          GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                        cuda_stream>>>(
              static_cast<T *>(ptr),
              static_cast<const T *>(grad_output_read.data),
              static_cast<const T *>(input_read.data),
              static_cast<const T *>(reduced_read.data), N, H, W, is_mean,
              is_masked, CurrentLayoutOptions().shared_views);
        });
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

std::shared_ptr<Tensor> ExpandSumForward(const std::shared_ptr<Tensor> &input,
                                         const int64_t dim,
                                         const bool keep_dim) {
  return ReduceOpForward<CubSumOp, IdentityFinalize, true>(input, dim,
                                                           keep_dim);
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
REGISTER_CUDA_REDUCTION_KERNEL(ExpandSumForward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxForward)
REGISTER_CUDA_REDUCTION_KERNEL(MinForward)
REGISTER_CUDA_REDUCTION_KERNEL(MeanBackward)
REGISTER_CUDA_REDUCTION_KERNEL(SumBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CUDA_REDUCTION_KERNEL
