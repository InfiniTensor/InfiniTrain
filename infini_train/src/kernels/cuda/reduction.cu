#include <cub/cub.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
__host__ __device__ constexpr float kInfinity =
    std::numeric_limits<float>::infinity();

__device__ __forceinline__ int64_t DecodeOffset(
    int64_t linear_idx, const common::StridedLayoutMeta &meta) {
  int64_t rem = linear_idx;
  int64_t off = 0;
  for (int d = 0; d < meta.ndim; ++d) {
    const int64_t coord = rem / meta.linear_strides[d];
    rem -= coord * meta.linear_strides[d];
    off += coord * meta.strides[d];
  }
  return off;
}

std::vector<int64_t> ExtractOuterStridesCuda(
    const std::vector<int64_t> &strides, int64_t actual_dim,
    bool has_kept_dim) {
  std::vector<int64_t> out;
  out.reserve(strides.size());
  for (size_t i = 0; i < strides.size(); ++i) {
    if (has_kept_dim && static_cast<int64_t>(i) == actual_dim) {
      continue;
    }
    out.push_back(strides[i]);
  }
  return out;
}

bool TryBuildOuterMeta(const std::vector<int64_t> &outer_dims,
                       const std::vector<int64_t> &outer_strides,
                       common::StridedLayoutMeta *out_meta) {
  std::vector<int64_t> eff_dims, eff_strides;
  common::CollapseStridedDims(outer_dims, outer_strides, eff_dims, eff_strides);
  if (eff_dims.size() > static_cast<size_t>(common::kMaxStridedDims)) {
    return false;
  }
  *out_meta = common::MakeStridedLayoutMeta(eff_dims, eff_strides);
  return true;
}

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

// Generic reduction kernel (contiguous fast path)
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceKernel(const T *input, T *output, int64_t N,
                                    int64_t H, int64_t W,
                                    FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  int64_t idx = blockIdx.x;
  if (idx >= N * W) {
    return;
  }

  int64_t n = idx / W;
  int64_t w = idx % W;

  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    int64_t input_idx = (n * H + h) * W + w;
    acc = CubOp<T, ReduceFunc>::Reduce(acc, input[input_idx]);
  }

  T reduced = BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(reduced, H);
  }
}

// Strided reduction kernel (POD <=8D outer layout + reduce_stride)
template <typename T, typename ReduceFunc, typename FinalizeOp, int BLOCK_SIZE>
__global__ void GenericReduceStridedKernel(const T *input, T *output,
                                           int64_t nw, int64_t H,
                                           common::StridedLayoutMeta outer_meta,
                                           int64_t reduce_stride,
                                           FinalizeOp finalize_op) {
  using BlockReduce = cub::BlockReduce<T, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t idx = blockIdx.x;
  if (idx >= nw) {
    return;
  }
  const int64_t base_off = DecodeOffset(idx, outer_meta);

  T acc = CubOp<T, ReduceFunc>::Init();
  for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
    acc = CubOp<T, ReduceFunc>::Reduce(acc, input[base_off + h * reduce_stride]);
  }

  T reduced = BlockReduce(temp_storage).Reduce(acc, CubOp<T, ReduceFunc>::Op());

  if (threadIdx.x == 0) {
    output[idx] = finalize_op(reduced, H);
  }
}

// Unified backward kernel (contiguous fast path)
template <typename T>
__global__ void GenericReduceBackwardKernel(T *grad_input, const T *grad_output,
                                            const T *input, const T *reduced,
                                            int64_t N, int64_t H, int64_t W,
                                            bool is_mean, bool is_masked) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H * W) {
    return;
  }

  int64_t n = idx / (H * W);
  int64_t hw = idx % (H * W);
  int64_t w = hw % W;

  int64_t reduced_idx = n * W + w;

  if (is_masked) {
    T selected = reduced[reduced_idx];
    T value = input[idx];
    grad_input[idx] = (value == selected) ? grad_output[reduced_idx] : T(0);
  } else {
    grad_input[idx] = grad_output[reduced_idx];
    if (is_mean) {
      T H_casted;
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
        H_casted = common::cuda::Cast<T>(static_cast<float>(H));
      } else {
        H_casted = common::cuda::Cast<T>(H);
      }
      grad_input[idx] /= H_casted;
    }
  }
}

// Unified strided backward kernel (POD <=8D metas for grad_output, input,
// reduced)
template <typename T>
__global__ void GenericReduceBackwardStridedKernel(
    T *grad_input, const T *grad_output, const T *input, const T *reduced,
    int64_t N, int64_t H, int64_t W, common::StridedLayoutMeta go_meta,
    common::StridedLayoutMeta in_outer_meta, int64_t in_reduce_stride,
    common::StridedLayoutMeta red_meta, bool is_mean, bool is_masked) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * H * W) {
    return;
  }

  const int64_t n = idx / (H * W);
  const int64_t hw = idx % (H * W);
  const int64_t h = hw / W;
  const int64_t w = hw % W;
  const int64_t reduced_idx = n * W + w;

  const int64_t go_off = DecodeOffset(reduced_idx, go_meta);
  if (is_masked) {
    const int64_t red_off = DecodeOffset(reduced_idx, red_meta);
    const int64_t in_off =
        DecodeOffset(reduced_idx, in_outer_meta) + h * in_reduce_stride;
    const T selected = reduced[red_off];
    const T value = input[in_off];
    grad_input[idx] = (value == selected) ? grad_output[go_off] : T(0);
  } else {
    T val = grad_output[go_off];
    if (is_mean) {
      T H_casted;
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>) {
        H_casted = common::cuda::Cast<T>(static_cast<float>(H));
      } else {
        H_casted = common::cuda::Cast<T>(H);
      }
      val /= H_casted;
    }
    grad_input[idx] = val;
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
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t H = input_dims[actual_dim];
  const int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      1LL, std::multiplies<int64_t>());
  const int64_t nw = N * W;
  if (nw == 0) {
    return output;
  }

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = static_cast<int>(nw);

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (input->IsContiguous()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N, H, W,
                  FinalizeOp<T>{});
        },
        "CUDA ReductionForward");
    return output;
  }

  std::shared_ptr<Tensor> in = input;
  std::vector<int64_t> outer_dims;
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (static_cast<int64_t>(i) != actual_dim) {
      outer_dims.push_back(input_dims[i]);
    }
  }
  const auto outer_strides =
      ExtractOuterStridesCuda(in->Strides(), actual_dim, true);
  common::StridedLayoutMeta outer_meta{};
  if (!TryBuildOuterMeta(outer_dims, outer_strides, &outer_meta)) {
    in = core::EnsureContiguous(in, "ReductionForward",
                                "reduction_rank_exceeds_max_dims");
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          GenericReduceKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(in->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N, H, W,
                  FinalizeOp<T>{});
        },
        "CUDA ReductionForward");
    return output;
  }

  const int64_t reduce_stride = in->Strides()[actual_dim];
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        GenericReduceStridedKernel<T, ReduceFunc, FinalizeOp<T>, BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(in->DataPtr()),
                static_cast<T *>(output->DataPtr()), nw, H, outer_meta,
                reduce_stride, FinalizeOp<T>{});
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
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, dtype, grad_output->GetDevice());

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t H = input_dims[actual_dim];
  const int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      1LL, std::multiplies<int64_t>());
  const int64_t total = N * H * W;
  if (total == 0) {
    return grad_input;
  }

  int threads_per_block = 256;
  int num_blocks = static_cast<int>((total + threads_per_block - 1) /
                                    threads_per_block);

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const bool all_contig =
      grad_output->IsContiguous() && (!input || input->IsContiguous()) &&
      (!reduced || reduced->IsContiguous());
  if (all_contig) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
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

  std::vector<int64_t> outer_dims;
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (static_cast<int64_t>(i) != actual_dim) {
      outer_dims.push_back(input_dims[i]);
    }
  }
  std::shared_ptr<Tensor> go = grad_output;
  std::shared_ptr<Tensor> in = input;
  std::shared_ptr<Tensor> red = reduced;

  common::StridedLayoutMeta go_meta{}, in_outer_meta{}, red_meta{};
  bool ok = TryBuildOuterMeta(
      outer_dims, ExtractOuterStridesCuda(go->Strides(), actual_dim, keep_dim),
      &go_meta);
  if (ok && is_masked) {
    ok = TryBuildOuterMeta(
             outer_dims,
             ExtractOuterStridesCuda(in->Strides(), actual_dim, true),
             &in_outer_meta) &&
         TryBuildOuterMeta(
             outer_dims,
             ExtractOuterStridesCuda(red->Strides(), actual_dim, keep_dim),
             &red_meta);
  }
  if (!ok) {
    go = core::EnsureContiguous(go, "ReductionBackward",
                                "reduction_rank_exceeds_max_dims");
    if (in) {
      in = core::EnsureContiguous(in, "ReductionBackward",
                                  "reduction_rank_exceeds_max_dims");
    }
    if (red) {
      red = core::EnsureContiguous(red, "ReductionBackward",
                                   "reduction_rank_exceeds_max_dims");
    }
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          GenericReduceBackwardKernel<<<num_blocks, threads_per_block, 0,
                                        cuda_stream>>>(
              static_cast<T *>(grad_input->DataPtr()),
              static_cast<const T *>(go->DataPtr()),
              in ? static_cast<const T *>(in->DataPtr()) : nullptr,
              red ? static_cast<const T *>(red->DataPtr()) : nullptr, N, H, W,
              is_mean, is_masked);
        },
        "CUDA ReductionBackward");
    return grad_input;
  }

  const int64_t in_reduce_stride =
      (is_masked && in) ? in->Strides()[actual_dim] : 0;
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        GenericReduceBackwardStridedKernel<<<num_blocks, threads_per_block, 0,
                                             cuda_stream>>>(
            static_cast<T *>(grad_input->DataPtr()),
            static_cast<const T *>(go->DataPtr()),
            in ? static_cast<const T *>(in->DataPtr()) : nullptr,
            red ? static_cast<const T *>(red->DataPtr()) : nullptr, N, H, W,
            go_meta, in_outer_meta, in_reduce_stride, red_meta, is_mean,
            is_masked);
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
