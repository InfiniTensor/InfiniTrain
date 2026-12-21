#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <cub/cub.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {
__host__ __device__ constexpr float kInfinity =
    std::numeric_limits<float>::infinity();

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

// Layout only affects indexing. Keep partial sums and the mean divisor in
// at least FP32, including when the axis length exceeds the FP16 range.
template <typename T>
using ReductionAccum =
    std::conditional_t<std::is_same_v<T, double>, double, float>;

// Generic reduction kernel
template <typename T, typename ReduceFunc, template <typename> class FinalizeOp,
          int BLOCK_SIZE, bool strided>
__global__ void GenericReduceKernel(
    const T *input, T *output, int64_t N, int64_t H, int64_t W,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  using Acc = ReductionAccum<T>;
  using BlockReduce = cub::BlockReduce<Acc, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  const int64_t n = idx / W;
  const int64_t w = idx % W;

  Acc acc = CubOp<Acc, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int64_t input_idx = (n * H + h) * W + w;
    if constexpr (strided)
      input_idx = CudaOffset(input_idx, layout.ndim, layout.out_strides,
                             layout.in_strides);
    acc = CubOp<Acc, ReduceFunc>::Reduce(
        acc, common::cuda::Cast<Acc>(input[input_idx]));
  }

  Acc reduced =
      BlockReduce(temp_storage).Reduce(acc, CubOp<Acc, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = common::cuda::Cast<T>(FinalizeOp<Acc>{}(reduced, H));
  }
}

// Unified backward kernel for Mean, Sum, Max, and Min
struct DenseReduceBackward {};
struct StridedReduceBackward {
  CudaUnaryLayout grad_output;
  CudaUnaryLayout input;
  CudaUnaryLayout reduced;
};

__device__ int64_t ReduceOffset(int64_t i, const CudaUnaryLayout &layout) {
  return CudaOffset(i, layout.ndim, layout.out_strides, layout.in_strides);
}

template <typename T, bool strided, typename Saved>
__global__ void GenericReduceBackwardKernel(
    T *grad_input, const T *grad_output, const Saved *input,
    const Saved *reduced, int64_t N, int64_t H, int64_t W, bool is_mean,
    bool is_masked,
    const INFINITRAIN_GRID_CONSTANT
        std::conditional_t<strided, StridedReduceBackward, DenseReduceBackward>
            layout) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H * W) {
    return;
  }

  int64_t n = idx / (H * W);
  int64_t hw = idx % (H * W);
  int64_t w = hw % W;

  int64_t reduced_idx = n * W + w;

  int64_t grad_idx = reduced_idx;
  if constexpr (strided)
    grad_idx = ReduceOffset(reduced_idx, layout.grad_output);
  if (is_masked) {
    int64_t input_idx = idx;
    if constexpr (strided) {
      reduced_idx = ReduceOffset(reduced_idx, layout.reduced);
      input_idx = ReduceOffset(idx, layout.input);
    }
    const Saved selected = reduced[reduced_idx];
    const Saved value = input[input_idx];
    grad_input[idx] = (value == selected) ? grad_output[grad_idx] : T(0);
  } else if (is_mean) {
    using Acc = ReductionAccum<T>;
    const Acc grad = common::cuda::Cast<Acc>(grad_output[grad_idx]);
    grad_input[idx] = common::cuda::Cast<T>(MeanFinalize<Acc>{}(grad, H));
  } else {
    grad_input[idx] = grad_output[grad_idx];
  }
}
}  // namespace

// Common forward implementation for reduce ops
template <typename ReduceFunc, template <typename> class FinalizeOp>
std::shared_ptr<Tensor> ReduceOpForward(const std::shared_ptr<Tensor> &input,
                                        const int64_t dim,
                                        const bool keep_dim) {
  const auto &input_dims = input->Dims();
  const auto actual_dim =
      layout::NormalizeDim(dim, std::max<size_t>(1, input_dims.size()));
  if (input_dims.empty()) {
    auto result = std::make_shared<Tensor>(input_dims, input->Dtype(),
                                           input->GetDevice());
    result->CopyFrom(*input);
    return result;
  }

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
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  const int num_blocks =
      CheckedInt32Size(output->NumElements(), "CUDA reduction blocks");
  if (!num_blocks) return output;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        auto launch = [&]<bool strided>(CudaUnaryLayout layout) {
          GenericReduceKernel<T, ReduceFunc, FinalizeOp, BLOCK_SIZE, strided>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N, H, W, layout);
          CUDA_CHECK(cudaGetLastError());
        };
        if (input->IsContiguous())
          launch.template operator()<false>({});
        else
          launch.template operator()<true>(
              MakeCudaUnaryLayout(input->Dims(), input->Strides()));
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
  const auto actual_dim =
      layout::NormalizeDim(dim, std::max<size_t>(1, input_dims.size()));
  if (input_dims.empty()) {
    if (!grad_output->Dims().empty())
      throw std::invalid_argument("Expected a scalar reduction gradient");
    auto result = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                           grad_output->GetDevice());
    result->CopyFrom(*grad_output);
    return result;
  }

  const auto &grad_dims = grad_output->Dims();
  CHECK_EQ(grad_dims.size(), input_dims.size() - (keep_dim ? 0 : 1));
  for (int64_t d = 0; d < static_cast<int64_t>(grad_dims.size()); ++d) {
    if (keep_dim && d == actual_dim) {
      CHECK_EQ(grad_dims[d], 1);
    } else {
      CHECK_EQ(grad_dims[d], input_dims[d + (!keep_dim && d >= actual_dim)]);
    }
  }
  if (is_masked) {
    CHECK(reduced->Dims() == grad_dims);
    CHECK(input->Dtype() == reduced->Dtype());
  }
  auto dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  int threads_per_block = 256;
  const int num_blocks =
      CheckedGridBlocks(grad_input->NumElements(), threads_per_block,
                        "CUDA reduction backward blocks");

  if (!num_blocks) return grad_input;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        auto launch = [&]<bool strided>(auto layout) {
          const auto typed_launch = [&]<typename Saved>() {
            GenericReduceBackwardKernel<T, strided, Saved>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<const T *>(grad_output->DataPtr()),
                    input ? static_cast<const Saved *>(input->DataPtr())
                          : nullptr,
                    reduced ? static_cast<const Saved *>(reduced->DataPtr())
                            : nullptr,
                    N, H, W, is_mean, is_masked, layout);
            CUDA_CHECK(cudaGetLastError());
          };
          // The selection mask compares the original values, independently of
          // the incoming cotangent's precision.
          if (input && input->Dtype() != dtype) {
            core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                input->Dtype(), typed_launch,
                "CUDA ReductionBackward saved values");
          } else {
            typed_launch.template operator()<T>();
          }
        };
        if (grad_output->IsContiguous() && (!input || input->IsContiguous()) &&
            (!reduced || reduced->IsContiguous())) {
          launch.template operator()<false>(DenseReduceBackward{});
        } else {
          const auto describe = [](const std::shared_ptr<Tensor> &tensor) {
            return tensor
                       ? MakeCudaUnaryLayout(tensor->Dims(), tensor->Strides())
                       : CudaUnaryLayout{};
          };
          launch.template operator()<true>(StridedReduceBackward{
              describe(grad_output), describe(input), describe(reduced)});
        }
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

#define REGISTER_CUDA_REDUCTION_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, true, false)

REGISTER_CUDA_REDUCTION_KERNEL(MeanForward)
REGISTER_CUDA_REDUCTION_KERNEL(SumForward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxForward)
REGISTER_CUDA_REDUCTION_KERNEL(MinForward)
REGISTER_CUDA_REDUCTION_KERNEL(MeanBackward)
REGISTER_CUDA_REDUCTION_KERNEL(SumBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MaxBackward)
REGISTER_CUDA_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CUDA_REDUCTION_KERNEL
