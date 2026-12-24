#include <algorithm>
#include <limits>

#include <cub/cub.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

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

// A block still handles one logical row. Only the mapping of reads changes,
// preserving lane assignment, reduction order, accumulation dtype and ties.
struct ReductionLayout {
  StridedIterator<1> rows;
  int64_t step = 0;
};

// Generic reduction kernel
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t N,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op,
                                    ReductionLayout layout, int64_t first) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t idx = first + blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  const size_t base = layout.rows.rank
                          ? layout.rows.Offset(idx)
                          : static_cast<size_t>(idx / W) * H * W + idx % W;
  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    const size_t input_idx = base + static_cast<size_t>(h) * layout.step;
    acc = CubOp<T, ReduceFunc>::Reduce(acc, input[input_idx]);
  }

  T reduced = BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(reduced, H);
  }
}

// Unified backward kernel for Mean, Sum, Max, and Min
template <typename T, typename Saved>
__global__ void GenericReduceBackwardKernel(T *grad_input, const T *grad_output,
                                            const Saved *input,
                                            const Saved *reduced, int64_t N,
                                            int64_t H, int64_t W, bool is_mean,
                                            bool is_masked,
                                            StridedIterator<1> grad_layout,
                                            StridedIterator<1> input_layout) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H * W) {
    return;
  }

  const int64_t n = idx / (H * W);
  const int64_t w = idx % W;
  const int64_t reduced_idx = n * W + w;
  const size_t grad_idx =
      grad_layout.rank ? grad_layout.Offset(reduced_idx) : reduced_idx;

  if (is_masked) {
    const Saved selected = reduced[reduced_idx];
    const size_t input_idx = input_layout.rank ? input_layout.Offset(idx) : idx;
    const Saved value = input[input_idx];
    grad_input[idx] = (value == selected) ? grad_output[grad_idx] : T(0);
  } else {
    grad_input[idx] = grad_output[grad_idx];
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

  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (!output->NumElements()) return output;
  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  ReductionLayout layout;
  layout.step = input->Strides()[actual_dim];
  if (!input->IsContiguous()) {
    for (size_t i = 0; i < input_dims.size(); ++i) {
      if (i != static_cast<size_t>(actual_dim))
        CHECK(layout.rows.Append(*input, i, {input.get()}));
    }
    layout.rows.narrow = layout.rows.Fits32();
  }
  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr int64_t limit = std::numeric_limits<int>::max();
        for (int64_t first = 0; first < N * W;) {
          const int rows = static_cast<int>(std::min(limit, N * W - first));
          GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
              <<<rows, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N, H, W, FinalizeOp<T>{},
                  layout, first);
          first += rows;
        }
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

  if (!grad_input->NumElements()) return grad_input;
  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  CHECK_EQ(grad_output->NumElements(), static_cast<size_t>(N * W));
  if (is_masked) {
    CHECK(input && reduced && input->Dtype() == reduced->Dtype());
    CHECK(input->GetDevice() == grad_output->GetDevice());
    CHECK(reduced->GetDevice() == input->GetDevice());
    CHECK(reduced->Dims() == grad_output->Dims());
  }
  const auto selected =
      is_masked && !reduced->IsContiguous() ? reduced->Contiguous() : reduced;
  StridedIterator<1> grad_layout, input_layout;
  if (!grad_output->IsContiguous())
    CHECK(grad_layout.Init(*grad_output, {grad_output.get()}));
  if (is_masked && !input->IsContiguous())
    CHECK(input_layout.Init(*input, {input.get()}));
  int threads_per_block = 256;
  const auto num_blocks = (N * H * W - 1) / threads_per_block + 1;
  CHECK_LE(num_blocks, std::numeric_limits<int>::max());

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // A mixed-precision downstream op may supply FP32 gradients for BF16
  // extrema. Compare in the saved dtype and copy gradients in their own dtype.
  auto launch = [&]<typename T, typename Saved>() {
    GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                  cuda_stream>>>(
        static_cast<T *>(grad_input->DataPtr()),
        static_cast<const T *>(grad_output->DataPtr()),
        input ? static_cast<const Saved *>(input->DataPtr()) : nullptr,
        selected ? static_cast<const Saved *>(selected->DataPtr()) : nullptr, N,
        H, W, is_mean, is_masked, grad_layout, input_layout);
  };
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        if (!is_masked || input->Dtype() == dtype) {
          launch.template operator()<T, T>();
        } else {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              input->Dtype(),
              [&]<typename Saved>() { launch.template operator()<T, Saved>(); },
              "CUDA ReductionBackward saved values");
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
