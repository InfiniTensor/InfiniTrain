#include <algorithm>

#include <cub/cub.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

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
                                    FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  int idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  int n = idx / W;
  int w = idx % W;

  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int input_idx = (n * H + h) * W + w;
    acc = CubOp<T, ReduceFunc>::Reduce(acc, input[input_idx]);
  }

  T reduced = BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(reduced, H);
  }
}

// Reducing a size-1 dimension is a pure copy. The generic kernel would launch
// one block per output element (millions of blocks for [1, 4096, 1024]),
// costing milliseconds; this fast path is a single flat elementwise pass.
template <typename T, typename FinalizeOp>
__global__ void ReduceSizeOneKernel(const T *__restrict__ input,
                                    T *__restrict__ output, int64_t total,
                                    FinalizeOp finalize_op) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  output[idx] = finalize_op(input[idx], 1);
}

// Fast path for reductions over a short dimension. The generic kernel launches
// one 256-thread block per output element, which is badly inefficient when H is
// only a handful of elements: the 4x4 -> 1x1 average pooling at the head of
// ResNet / MobileNet produced tens of thousands of blocks that each reduced
// four values. One thread per output element keeps the whole reduction in
// registers.
template <typename T, typename ReduceFunc, typename FinalizeOp>
__global__ void ReduceShortDimKernel(const T *__restrict__ input,
                                     T *__restrict__ output, int64_t N,
                                     int64_t H, int64_t W,
                                     FinalizeOp finalize_op) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * W) {
    return;
  }
  const int64_t n = idx / W;
  const int64_t w = idx - n * W;
  const T *base = input + (n * H) * W + w;
  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = 0; h < H; ++h) {
    acc = CubOp<T, ReduceFunc>::Reduce(acc, base[h * W]);
  }
  output[idx] = finalize_op(acc, H);
}

// Match PyTorch's CUDA reduction order for contiguous float mean over short
// rows (W == 1, H < 128): vt0=4 independent accumulators per lane followed by
// the same warp-shuffle tree PyTorch's Reduce.cuh uses. This keeps GlobalAvg
// Pool output bitwise equal to PyTorch's output_size=(1,1) mean fast path.
__host__ __device__ inline int MeanLastPow2(int n) {
  n |= (n >> 1);
  n |= (n >> 2);
  n |= (n >> 4);
  n |= (n >> 8);
  n |= (n >> 16);
  return n - (n >> 1);
}

__global__ void MeanRowsPyTorchOrderKernel(const float *__restrict__ input,
                                           float *__restrict__ output,
                                           int64_t N, int64_t H, float factor) {
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;
  const int lanes = blockDim.x;
  const bool valid = n < N;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    const float *row = input + n * H;
    int64_t idx = lane;
    while (idx + 3 * lanes < H) {
      for (int k = 0; k < 4; ++k) {
        acc[k] += row[idx + static_cast<int64_t>(k) * lanes];
      }
      idx += 4 * lanes;
    }
    for (int k = 0; k < 4; ++k) {
      if (idx >= H) break;
      acc[k] += row[idx];
      idx += lanes;
    }
  }
  float sum = acc[0];
  for (int k = 1; k < 4; ++k) sum += acc[k];
  for (int offset = lanes >> 1; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (valid && lane == 0) {
    output[n] = sum * factor;
  }
}

// Unified backward kernel for Mean, Sum, Max, and Min
template <typename T>
__global__ void GenericReduceBackwardKernel(T *grad_input, const T *grad_output,
                                            const T *input, const T *reduced,
                                            int64_t N, int64_t H, int64_t W,
                                            bool is_mean, bool is_masked) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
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
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<FinalizeOp<T>, MeanFinalize<T>>) {
          if (W == 1 && H > 1 && H < 128) {
            constexpr int kMaxThreads = 512;
            const int h_i = static_cast<int>(H);
            const int n_pow2 = N < kMaxThreads
                                   ? MeanLastPow2(static_cast<int>(N))
                                   : kMaxThreads;
            const int h_pow2 =
                h_i < kMaxThreads ? MeanLastPow2(h_i) : kMaxThreads;
            int bw = std::min(h_pow2, 32);
            int bh = std::min(n_pow2, kMaxThreads / bw);
            bw = std::min(h_pow2, kMaxThreads / bh);
            const int64_t grid = (N + bh - 1) / bh;
            const float factor =
                static_cast<float>(N) / static_cast<float>(N * H);
            MeanRowsPyTorchOrderKernel<<<grid, dim3(bw, bh), 0, cuda_stream>>>(
                static_cast<const float *>(input->DataPtr()),
                static_cast<float *>(output->DataPtr()), N, H, factor);
            return;
          }
        }
        if (H == 1) {
          const int64_t total = N * W;
          ReduceSizeOneKernel<T, FinalizeOp<T>>
              <<<(total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                 cuda_stream>>>(static_cast<const T *>(input->DataPtr()),
                                static_cast<T *>(output->DataPtr()), total,
                                FinalizeOp<T>{});
        } else if (H <= 32) {
          const int64_t total = N * W;
          ReduceShortDimKernel<T, ReduceFunc, FinalizeOp<T>>
              <<<(total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                 cuda_stream>>>(static_cast<const T *>(input->DataPtr()),
                                static_cast<T *>(output->DataPtr()), N, H, W,
                                FinalizeOp<T>{});
        } else {
          GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N, H, W,
                  FinalizeOp<T>{});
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
        GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                      cuda_stream>>>(
            static_cast<T *>(grad_input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            input ? static_cast<const T *>(input->DataPtr()) : nullptr,
            reduced ? static_cast<const T *>(reduced->DataPtr()) : nullptr, N,
            H, W, is_mean, is_masked);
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
