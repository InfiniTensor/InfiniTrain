#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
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

constexpr int kSliceMaxPodDims = common::kMaxStridedDims;  // 8
constexpr int kMaxFusedConcatInputs = 4;

template <typename T>
__device__ __forceinline__ void WriteOrAccum(T *dst, int64_t dst_idx, T val,
                                             bool accumulate) {
  if (!accumulate) {
    dst[dst_idx] = val;
    return;
  }
  if constexpr (!std::is_integral_v<T> && !std::is_same_v<T, float> &&
                !std::is_same_v<T, double>) {
    float acc =
        common::cuda::Cast<float>(dst[dst_idx]) + common::cuda::Cast<float>(val);
    dst[dst_idx] = common::cuda::Cast<T>(acc);
  } else {
    dst[dst_idx] = dst[dst_idx] + val;
  }
}

__device__ __forceinline__ int64_t ComputeStridedOffset(
    int64_t idx, const common::StridedLayoutMeta &meta) {
  int64_t rem = idx;
  int64_t off = 0;
  for (int i = 0; i < meta.ndim; ++i) {
    int64_t c = rem / meta.linear_strides[i];
    rem %= meta.linear_strides[i];
    off += c * meta.strides[i];
  }
  return off;
}

struct SliceScatterPodMeta {
  int ndim = 0;
  int64_t new_dims[kSliceMaxPodDims] = {0};
  int64_t starts[kSliceMaxPodDims] = {0};
  int64_t steps[kSliceMaxPodDims] = {0};
  int64_t dst_strides[kSliceMaxPodDims] = {0};
  int64_t src_strides[kSliceMaxPodDims] = {0};
  int64_t out_linear_strides[kSliceMaxPodDims] = {0};
};

// Fast path for single-axis slice with contiguous grad_output:
// parent shape collapsed to (outer, parent_d, inner), slice is
// (outer, slice_d, inner) mapped via d_dst = start + d_src * step.
template <typename T>
__global__ void SliceScatterSingleDimContigKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t parent_d, int64_t slice_d, int64_t inner, int64_t start,
    int64_t step, int64_t total_elements, bool accumulate) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elements) {
    return;
  }
  int64_t dst_idx;
  if (inner == 1) {
    if (parent_d == slice_d * step) {
      dst_idx = idx * step + start;
    } else {
      int64_t outer_i = idx / slice_d;
      int64_t d_i = idx - outer_i * slice_d;
      dst_idx = outer_i * parent_d + start + d_i * step;
    }
  } else {
    int64_t inner_i = idx % inner;
    int64_t tmp = idx / inner;
    int64_t d_i = tmp % slice_d;
    int64_t outer_i = tmp / slice_d;
    dst_idx = (outer_i * parent_d + start + d_i * step) * inner + inner_i;
  }
  WriteOrAccum(grad_input, dst_idx, grad_output[idx], accumulate);
}

// 128-bit vectorized fast path for single-axis contiguous step==1 write
// (e.g. QKV slice write when !accumulate and all byte strides are 16-byte
// aligned).
__global__ void SliceScatterSingleDimVec16WriteKernel(
    const uint4 *__restrict__ grad_output, uint4 *__restrict__ grad_input,
    int64_t parent_vec_cols, int64_t slice_vec_cols, int64_t start_vec_col,
    int64_t total_vecs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  int64_t row = idx / slice_vec_cols;
  int64_t col = idx - row * slice_vec_cols;
  grad_input[row * parent_vec_cols + start_vec_col + col] = grad_output[idx];
}

// POD by-value general strided scatter kernel (ndim <= 8, zero H2D memcpy).
template <typename T>
__global__ void SliceScatterPodKernel(const T *__restrict__ grad_output,
                                      T *__restrict__ grad_input,
                                      SliceScatterPodMeta meta,
                                      int64_t total_elements, bool accumulate) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }
  int64_t rem = out_idx;
  int64_t src_off = 0;
  int64_t dst_off = 0;
  for (int i = 0; i < meta.ndim; ++i) {
    int64_t c = rem / meta.out_linear_strides[i];
    rem -= c * meta.out_linear_strides[i];
    src_off += c * meta.src_strides[i];
    dst_off += (meta.starts[i] + c * meta.steps[i]) * meta.dst_strides[i];
  }
  WriteOrAccum(grad_input, dst_off, grad_output[src_off], accumulate);
}

// Heap metadata fallback for ndim > 8 (never truncates dimensions).
template <typename T>
__global__ void SliceScatterHeapKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    const int64_t *new_dims, const int64_t *starts, const int64_t *steps,
    const int64_t *dst_strides, const int64_t *src_strides,
    const int64_t *out_linear_strides, int num_dims, int64_t total_elements,
    bool accumulate) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }
  int64_t rem = out_idx;
  int64_t src_off = 0;
  int64_t dst_off = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t c = rem / out_linear_strides[i];
    rem -= c * out_linear_strides[i];
    src_off += c * src_strides[i];
    dst_off += (starts[i] + c * steps[i]) * dst_strides[i];
  }
  WriteOrAccum(grad_input, dst_off, grad_output[src_off], accumulate);
}

// Layer 3 Fused Interleaved K=2 kernel (covers Llama RoPE even/odd slices).
template <typename T>
__global__ void SliceFusedInterleave2ContigKernel(
    const T *__restrict__ even_in, const T *__restrict__ odd_in,
    T *__restrict__ grad_input, int64_t half_d, int64_t inner,
    int64_t total_pairs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }
  if (inner == 1) {
    int64_t base = idx * 2;
    grad_input[base] = even_in[idx];
    grad_input[base + 1] = odd_in[idx];
  } else {
    int64_t inner_i = idx % inner;
    int64_t tmp = idx / inner;
    int64_t d_i = tmp % half_d;
    int64_t outer_i = tmp / half_d;
    int64_t base = (outer_i * (half_d * 2) + d_i * 2) * inner + inner_i;
    grad_input[base] = even_in[idx];
    grad_input[base + inner] = odd_in[idx];
  }
}

template <typename T>
__global__ void SliceFusedInterleave2StridedKernel(
    const T *__restrict__ even_in, const T *__restrict__ odd_in,
    T *__restrict__ grad_input, common::StridedLayoutMeta even_meta,
    common::StridedLayoutMeta odd_meta, int64_t half_d, int64_t inner,
    int64_t total_pairs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }
  const int64_t e_off = ComputeStridedOffset(idx, even_meta);
  const int64_t o_off = ComputeStridedOffset(idx, odd_meta);
  if (inner == 1) {
    int64_t base = idx * 2;
    grad_input[base] = even_in[e_off];
    grad_input[base + 1] = odd_in[o_off];
  } else {
    int64_t inner_i = idx % inner;
    int64_t tmp = idx / inner;
    int64_t d_i = tmp % half_d;
    int64_t outer_i = tmp / half_d;
    int64_t base = (outer_i * (half_d * 2) + d_i * 2) * inner + inner_i;
    grad_input[base] = even_in[e_off];
    grad_input[base + inner] = odd_in[o_off];
  }
}

// Layer 3 Fused Disjoint Concat Partition (K <= 4, covers QKV 3-way split).
template <typename T>
struct FusedConcatPodArgs {
  int num_inputs = 0;
  const T *ptrs[kMaxFusedConcatInputs] = {nullptr};
  int64_t starts[kMaxFusedConcatInputs] = {0};
  int64_t ends[kMaxFusedConcatInputs] = {0};
  int64_t lens[kMaxFusedConcatInputs] = {0};
  bool is_contig[kMaxFusedConcatInputs] = {false};
  common::StridedLayoutMeta metas[kMaxFusedConcatInputs];
};

template <typename T>
__global__ void SliceFusedConcatKernel(FusedConcatPodArgs<T> args,
                                       T *__restrict__ grad_input,
                                       int64_t parent_d, int64_t inner,
                                       int64_t total_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elements) {
    return;
  }
  int64_t inner_i = (inner == 1) ? 0 : (idx % inner);
  int64_t tmp = (inner == 1) ? idx : (idx / inner);
  int64_t d_i = tmp % parent_d;
  int64_t outer_i = tmp / parent_d;

  int k = args.num_inputs - 1;
  for (int i = 0; i < args.num_inputs - 1; ++i) {
    if (d_i < args.ends[i]) {
      k = i;
      break;
    }
  }
  int64_t local_d = d_i - args.starts[k];
  int64_t src_linear = (outer_i * args.lens[k] + local_d) * inner + inner_i;
  int64_t src_off = args.is_contig[k]
                        ? src_linear
                        : ComputeStridedOffset(src_linear, args.metas[k]);
  grad_input[idx] = args.ptrs[k][src_off];
}

// 128-bit vectorized fused concat kernel when all inputs are contiguous and
// every segment's inner byte stride is a multiple of 16 bytes (hits QKV!).
struct FusedConcatVec16Args {
  int num_inputs = 0;
  const uint4 *ptrs[kMaxFusedConcatInputs] = {nullptr};
  int64_t starts_vec[kMaxFusedConcatInputs] = {0};
  int64_t ends_vec[kMaxFusedConcatInputs] = {0};
  int64_t lens_vec[kMaxFusedConcatInputs] = {0};
};

__global__ void SliceFusedConcatVec16Kernel(FusedConcatVec16Args args,
                                            uint4 *__restrict__ grad_input,
                                            int64_t parent_vec_cols,
                                            int64_t total_vecs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  int64_t row = idx / parent_vec_cols;
  int64_t col = idx - row * parent_vec_cols;

  int k = args.num_inputs - 1;
  for (int i = 0; i < args.num_inputs - 1; ++i) {
    if (col < args.ends_vec[i]) {
      k = i;
      break;
    }
  }
  int64_t local_col = col - args.starts_vec[k];
  grad_input[idx] = args.ptrs[k][row * args.lens_vec[k] + local_col];
}

int DetectSingleSliceDim(const std::vector<int64_t> &parent_dims,
                         const std::vector<int64_t> &starts,
                         const std::vector<int64_t> &ends,
                         const std::vector<int64_t> &steps) {
  int single_dim = -1;
  for (size_t d = 0; d < parent_dims.size(); ++d) {
    const bool full = (starts[d] == 0 && ends[d] == parent_dims[d] &&
                       steps[d] == 1);
    if (!full) {
      if (single_dim != -1) {
        return -1;
      }
      single_dim = static_cast<int>(d);
    }
  }
  return single_dim;
}

}  // namespace

template <typename T>
__global__ void SliceForwardKernel(const T *input, T *output,
                                   const int64_t *new_dims,
                                   const int64_t *starts, const int64_t *steps,
                                   const int64_t *in_strides,
                                   const int64_t *out_strides, int num_dims,
                                   int64_t total_elements) {
  int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
  }

  output[out_idx] = input[in_index];
}

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  const int64_t num_dims = dims.size();

  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims.push_back(
        ends[i] > starts[i] ? (ends[i] - starts[i] - 1) / steps[i] + 1 : 0);
  }

  auto dtype = input->Dtype();
  auto new_tensor =
      std::make_shared<Tensor>(new_dims, dtype, input->GetDevice());
  if (new_tensor->NumElements() == 0) {
    return new_tensor;
  }

  std::vector<int64_t> src_strides(dims.size(), 0),
      dst_strides(new_dims.size(), 0);
  int64_t stride = 1;
  for (int i = dims.size() - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  stride = 1;
  for (int i = new_dims.size() - 1; i >= 0; --i) {
    dst_strides[i] = stride;
    stride *= new_dims[i];
  }

  int64_t total_elements = stride;

  int64_t *new_dims_dev, *starts_dev, *steps_dev, *input_strides_dev,
      *output_strides_dev;

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  cudaMallocAsync(&new_dims_dev,
                  (ends.size() + starts.size() + steps.size() + dims.size() +
                   new_dims.size()) *
                      sizeof(int64_t),
                  stream);
  starts_dev = new_dims_dev + ends.size();
  steps_dev = starts_dev + starts.size();
  input_strides_dev = steps_dev + steps.size();
  output_strides_dev = input_strides_dev + dims.size();

  cudaMemcpyAsync(new_dims_dev, new_dims.data(), ends.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(starts_dev, starts.data(), starts.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(steps_dev, steps.data(), steps.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(input_strides_dev, src_strides.data(),
                  dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);
  cudaMemcpyAsync(output_strides_dev, dst_strides.data(),
                  new_dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        SliceForwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(new_tensor->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev, num_dims,
            total_elements);
      },
      "CUDA SliceForward");

  cudaFreeAsync(new_dims_dev, stream);

  return new_tensor;
}

template <typename T>
__global__ void SliceBackwardKernel(const T *grad_output, T *grad_input,
                                    const int64_t *new_dims,
                                    const int64_t *starts, const int64_t *steps,
                                    const int64_t *in_strides,
                                    const int64_t *out_strides, int num_dims,
                                    int64_t total_elements) {
  int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
  }
  grad_input[in_index] = grad_output[out_idx];
}

void SliceBackwardScatterAdd(const std::shared_ptr<Tensor> &grad_output,
                             const std::shared_ptr<Tensor> &grad_input,
                             const std::vector<int64_t> &starts,
                             const std::vector<int64_t> &ends,
                             const std::vector<int64_t> &steps,
                             bool accumulate) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  const auto &parent_dims = grad_input->Dims();
  CHECK_EQ(starts.size(), parent_dims.size());
  CHECK(grad_input->IsContiguous())
      << "SliceBackwardScatterAdd requires contiguous grad_input.";

  const int64_t total_elements =
      static_cast<int64_t>(grad_output->NumElements());
  if (total_elements == 0) {
    return;
  }

  std::vector<int64_t> new_dims(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims[i] =
        ends[i] > starts[i] ? (ends[i] - starts[i] - 1) / steps[i] + 1 : 0;
  }
  CHECK(new_dims == grad_output->Dims())
      << "SliceBackwardScatterAdd: grad_output dims mismatch.";

  const auto dtype = grad_output->Dtype();
  CHECK(dtype == grad_input->Dtype());
  const auto device = grad_input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreads = 256;
  const int single_dim =
      DetectSingleSliceDim(parent_dims, starts, ends, steps);

  // Fast Path 1: single-axis slice with contiguous grad_output.
  if (single_dim >= 0 && grad_output->IsContiguous()) {
    int64_t inner = 1;
    for (size_t d = static_cast<size_t>(single_dim) + 1; d < parent_dims.size();
         ++d) {
      inner *= parent_dims[d];
    }
    const int64_t parent_d = parent_dims[static_cast<size_t>(single_dim)];
    const int64_t slice_d = new_dims[static_cast<size_t>(single_dim)];
    const int64_t start = starts[static_cast<size_t>(single_dim)];
    const int64_t step = steps[static_cast<size_t>(single_dim)];

    // 128-bit vectorized write when !accumulate, step == 1, and aligned.
    const size_t elem_size = kDataTypeToSize.at(dtype);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(grad_output->DataPtr());
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(grad_input->DataPtr());
    const int64_t parent_row_bytes = parent_d * inner * static_cast<int64_t>(elem_size);
    const int64_t slice_row_bytes = slice_d * inner * static_cast<int64_t>(elem_size);
    const int64_t start_bytes = start * inner * static_cast<int64_t>(elem_size);
    if (!accumulate && step == 1 && (src_addr % 16 == 0) &&
        (dst_addr % 16 == 0) && (parent_row_bytes % 16 == 0) &&
        (slice_row_bytes % 16 == 0) && (start_bytes % 16 == 0)) {
      const int64_t total_vecs =
          (total_elements * static_cast<int64_t>(elem_size)) / 16;
      const int blocks =
          static_cast<int>((total_vecs + kThreads - 1) / kThreads);
      SliceScatterSingleDimVec16WriteKernel<<<blocks, kThreads, 0, stream>>>(
          static_cast<const uint4 *>(grad_output->DataPtr()),
          static_cast<uint4 *>(grad_input->DataPtr()), parent_row_bytes / 16,
          slice_row_bytes / 16, start_bytes / 16, total_vecs);
      core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward",
                                  !accumulate, 0, "single_dim_vec16_write");
      return;
    }

    const int blocks =
        static_cast<int>((total_elements + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          SliceScatterSingleDimContigKernel<T><<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), parent_d, slice_d, inner,
              start, step, total_elements, accumulate);
        },
        "CUDA SliceBackwardScatterAdd(single_dim)");
    core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward",
                                !accumulate, 0,
                                accumulate ? "single_dim_scatter_add"
                                           : "single_dim_scatter_write");
    return;
  }

  const size_t ndim = parent_dims.size();
  std::vector<int64_t> dst_strides(ndim, 1);
  for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
    dst_strides[static_cast<size_t>(i)] =
        dst_strides[static_cast<size_t>(i) + 1] *
        parent_dims[static_cast<size_t>(i) + 1];
  }
  std::vector<int64_t> out_linear_strides(ndim, 1);
  for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
    out_linear_strides[static_cast<size_t>(i)] =
        out_linear_strides[static_cast<size_t>(i) + 1] *
        new_dims[static_cast<size_t>(i) + 1];
  }
  const auto &src_strides = grad_output->Strides();

  const int blocks =
      static_cast<int>((total_elements + kThreads - 1) / kThreads);

  // Fast Path 2: POD by-value metadata (ndim <= 8, zero cudaMallocAsync / H2D).
  if (ndim <= static_cast<size_t>(kSliceMaxPodDims)) {
    SliceScatterPodMeta meta{};
    meta.ndim = static_cast<int>(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      meta.new_dims[i] = new_dims[i];
      meta.starts[i] = starts[i];
      meta.steps[i] = steps[i];
      meta.dst_strides[i] = dst_strides[i];
      meta.src_strides[i] = src_strides[i];
      meta.out_linear_strides[i] = out_linear_strides[i];
    }
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          SliceScatterPodKernel<T><<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), meta, total_elements,
              accumulate);
        },
        "CUDA SliceBackwardScatterAdd(pod)");
    core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward",
                                !accumulate, 0,
                                accumulate ? "pod_scatter_add"
                                           : "pod_scatter_write");
    return;
  }

  // Fallback for ndim > 8: single packed H2D copy.
  const size_t total_meta = 6 * ndim;
  std::vector<int64_t> host_buf;
  host_buf.reserve(total_meta);
  host_buf.insert(host_buf.end(), new_dims.begin(), new_dims.end());
  host_buf.insert(host_buf.end(), starts.begin(), starts.end());
  host_buf.insert(host_buf.end(), steps.begin(), steps.end());
  host_buf.insert(host_buf.end(), dst_strides.begin(), dst_strides.end());
  host_buf.insert(host_buf.end(), src_strides.begin(), src_strides.end());
  host_buf.insert(host_buf.end(), out_linear_strides.begin(),
                  out_linear_strides.end());

  int64_t *dev_buf = nullptr;
  const size_t meta_bytes = total_meta * sizeof(int64_t);
  cudaMallocAsync(&dev_buf, meta_bytes, stream);
  cudaMemcpyAsync(dev_buf, host_buf.data(), meta_bytes, cudaMemcpyHostToDevice,
                  stream);

  const int64_t *new_dims_dev = dev_buf;
  const int64_t *starts_dev = dev_buf + ndim;
  const int64_t *steps_dev = dev_buf + 2 * ndim;
  const int64_t *dst_strides_dev = dev_buf + 3 * ndim;
  const int64_t *src_strides_dev = dev_buf + 4 * ndim;
  const int64_t *out_linear_dev = dev_buf + 5 * ndim;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        SliceScatterHeapKernel<T><<<blocks, kThreads, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, dst_strides_dev, src_strides_dev, out_linear_dev,
            static_cast<int>(ndim), total_elements, accumulate);
      },
      "CUDA SliceBackwardScatterAdd(heap>8D)");
  cudaFreeAsync(dev_buf, stream);
  core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward",
                              !accumulate, meta_bytes, "heap_gt8d_scatter");
}

std::shared_ptr<Tensor> SliceBackwardFused(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    const std::vector<int64_t> &parent_dims, int64_t slice_dim,
    const std::vector<int64_t> &starts, const std::vector<int64_t> &steps,
    bool is_interleaved) {
  CHECK(!grad_outputs.empty());
  const auto dtype = grad_outputs[0]->Dtype();
  const auto device = grad_outputs[0]->GetDevice();
  // Proven 100% disjoint full coverage -> NO Fill(0.0) needed!
  auto grad_input = std::make_shared<Tensor>(parent_dims, dtype, device);
  const int64_t total_elements = static_cast<int64_t>(grad_input->NumElements());
  if (total_elements == 0) {
    return grad_input;
  }

  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  int64_t inner = 1;
  for (size_t d = static_cast<size_t>(slice_dim) + 1; d < parent_dims.size();
       ++d) {
    inner *= parent_dims[d];
  }
  const int64_t parent_d = parent_dims[static_cast<size_t>(slice_dim)];
  const size_t k = grad_outputs.size();
  constexpr int kThreads = 256;

  // Fused Fast Path A: Interleaved K=2 with even parent_d (Llama RoPE!).
  if (is_interleaved && k == 2 && (parent_d % 2 == 0)) {
    const auto &g0 = grad_outputs[0];
    const auto &g1 = grad_outputs[1];
    const int64_t half_d = parent_d / 2;
    const int64_t total_pairs = total_elements / 2;
    const int blocks =
        static_cast<int>((total_pairs + kThreads - 1) / kThreads);

    if (g0->IsContiguous() && g1->IsContiguous()) {
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            SliceFusedInterleave2ContigKernel<T>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(g0->DataPtr()),
                    static_cast<const T *>(g1->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), half_d, inner,
                    total_pairs);
          },
          "CUDA SliceBackwardFused(interleave2_contig)");
      core::RecordGradientScatter(*g0, *grad_input, "SliceBackwardFused", true,
                                  0, "fused_interleave2_contig");
      return grad_input;
    }

    std::vector<int64_t> ed0, es0, ed1, es1;
    common::CollapseStridedDims(g0->Dims(), g0->Strides(), ed0, es0);
    common::CollapseStridedDims(g1->Dims(), g1->Strides(), ed1, es1);
    if (ed0.size() <= static_cast<size_t>(kSliceMaxPodDims) &&
        ed1.size() <= static_cast<size_t>(kSliceMaxPodDims)) {
      auto m0 = common::MakeStridedLayoutMeta(ed0, es0);
      auto m1 = common::MakeStridedLayoutMeta(ed1, es1);
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            SliceFusedInterleave2StridedKernel<T>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(g0->DataPtr()),
                    static_cast<const T *>(g1->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), m0, m1, half_d,
                    inner, total_pairs);
          },
          "CUDA SliceBackwardFused(interleave2_strided)");
      core::RecordGradientScatter(*g0, *grad_input, "SliceBackwardFused", true,
                                  0, "fused_interleave2_strided");
      return grad_input;
    }
  }

  // Fused Fast Path B: Disjoint Contiguous Partition K <= 4 (QKV!).
  if (!is_interleaved && k <= static_cast<size_t>(kMaxFusedConcatInputs)) {
    bool all_contig = true;
    bool all_pod_ok = true;
    std::vector<common::StridedLayoutMeta> metas(k);
    for (size_t i = 0; i < k; ++i) {
      if (!grad_outputs[i]->IsContiguous()) {
        all_contig = false;
        std::vector<int64_t> ed, es;
        common::CollapseStridedDims(grad_outputs[i]->Dims(),
                                    grad_outputs[i]->Strides(), ed, es);
        if (ed.size() > static_cast<size_t>(kSliceMaxPodDims)) {
          all_pod_ok = false;
          break;
        }
        metas[i] = common::MakeStridedLayoutMeta(ed, es);
      }
    }

    // 128-bit vectorized fused concat when all inputs are contiguous & aligned.
    if (all_contig) {
      const size_t elem_size = kDataTypeToSize.at(dtype);
      const int64_t parent_row_bytes =
          parent_d * inner * static_cast<int64_t>(elem_size);
      bool vec16_ok =
          (reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0) &&
          (parent_row_bytes % 16 == 0);
      FusedConcatVec16Args vargs{};
      vargs.num_inputs = static_cast<int>(k);
      for (size_t i = 0; i < k && vec16_ok; ++i) {
        const int64_t len_i =
            grad_outputs[i]->Dims()[static_cast<size_t>(slice_dim)];
        const int64_t start_bytes =
            starts[i] * inner * static_cast<int64_t>(elem_size);
        const int64_t len_bytes =
            len_i * inner * static_cast<int64_t>(elem_size);
        if ((reinterpret_cast<uintptr_t>(grad_outputs[i]->DataPtr()) % 16 !=
             0) ||
            (start_bytes % 16 != 0) || (len_bytes % 16 != 0)) {
          vec16_ok = false;
          break;
        }
        vargs.ptrs[i] = static_cast<const uint4 *>(grad_outputs[i]->DataPtr());
        vargs.starts_vec[i] = start_bytes / 16;
        vargs.ends_vec[i] = (start_bytes + len_bytes) / 16;
        vargs.lens_vec[i] = len_bytes / 16;
      }
      if (vec16_ok) {
        const int64_t total_vecs =
            (total_elements * static_cast<int64_t>(elem_size)) / 16;
        const int blocks =
            static_cast<int>((total_vecs + kThreads - 1) / kThreads);
        SliceFusedConcatVec16Kernel<<<blocks, kThreads, 0, stream>>>(
            vargs, static_cast<uint4 *>(grad_input->DataPtr()),
            parent_row_bytes / 16, total_vecs);
        core::RecordGradientScatter(*grad_outputs[0], *grad_input,
                                    "SliceBackwardFused", true, 0,
                                    "fused_concat_vec16");
        return grad_input;
      }
    }

    if (all_pod_ok) {
      const int blocks =
          static_cast<int>((total_elements + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            FusedConcatPodArgs<T> args{};
            args.num_inputs = static_cast<int>(k);
            for (size_t i = 0; i < k; ++i) {
              const int64_t len_i =
                  grad_outputs[i]->Dims()[static_cast<size_t>(slice_dim)];
              args.ptrs[i] = static_cast<const T *>(grad_outputs[i]->DataPtr());
              args.starts[i] = starts[i];
              args.ends[i] = starts[i] + len_i;
              args.lens[i] = len_i;
              args.is_contig[i] = grad_outputs[i]->IsContiguous();
              args.metas[i] = metas[i];
            }
            SliceFusedConcatKernel<T><<<blocks, kThreads, 0, stream>>>(
                args, static_cast<T *>(grad_input->DataPtr()), parent_d, inner,
                total_elements);
          },
          "CUDA SliceBackwardFused(concat_pod)");
      core::RecordGradientScatter(*grad_outputs[0], *grad_input,
                                  "SliceBackwardFused", true, 0,
                                  "fused_concat_pod");
      return grad_input;
    }
  }

  // General fallback for K > 4 or non-even interleaved or >8D: still skips
  // Fill(0) because disjoint full coverage is already proven!
  std::vector<int64_t> full_starts(parent_dims.size(), 0);
  std::vector<int64_t> full_ends = parent_dims;
  std::vector<int64_t> full_steps(parent_dims.size(), 1);
  for (size_t i = 0; i < k; ++i) {
    full_starts[static_cast<size_t>(slice_dim)] = starts[i];
    full_steps[static_cast<size_t>(slice_dim)] = steps[i];
    if (is_interleaved) {
      full_ends[static_cast<size_t>(slice_dim)] = parent_d;
    } else {
      full_ends[static_cast<size_t>(slice_dim)] =
          starts[i] + grad_outputs[i]->Dims()[static_cast<size_t>(slice_dim)];
    }
    SliceBackwardScatterAdd(grad_outputs[i], grad_input, full_starts, full_ends,
                            full_steps, /*accumulate=*/false);
  }
  return grad_input;
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());

  auto grad_output_dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output_dtype,
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);
  if (grad_output->NumElements() == 0) {
    return grad_input;
  }

  // Layer 1 (Mode B / POD + native strided grad_output + fast single-dim path)
  // whenever Phase 8 backward optimization is enabled.
  if (core::GetSliceBackwardMode() != core::SliceBackwardMode::kLegacy) {
    SliceBackwardScatterAdd(grad_output, grad_input, starts, ends, steps,
                            /*accumulate=*/false);
    return grad_input;
  }

  // Legacy path (Mode A) preserved verbatim for A/B/C/D ablation.
  const int64_t num_dims = dims.size();
  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims.push_back(
        ends[i] > starts[i] ? (ends[i] - starts[i] - 1) / steps[i] + 1 : 0);
  }

  std::vector<int64_t> src_strides(dims.size());
  int64_t stride = 1;
  for (int i = src_strides.size() - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  std::vector<int64_t> dst_strides(new_dims.size());
  stride = 1;
  for (int i = dst_strides.size() - 1; i >= 0; --i) {
    dst_strides[i] = stride;
    stride *= new_dims[i];
  }

  int64_t total_elements = stride;

  int64_t *new_dims_dev, *starts_dev, *steps_dev, *input_strides_dev,
      *output_strides_dev;

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t meta_bytes =
      (ends.size() + starts.size() + steps.size() + dims.size() +
       new_dims.size()) *
      sizeof(int64_t);
  cudaMallocAsync(&new_dims_dev, meta_bytes, stream);
  starts_dev = new_dims_dev + ends.size();
  steps_dev = starts_dev + starts.size();
  input_strides_dev = steps_dev + steps.size();
  output_strides_dev = input_strides_dev + dims.size();

  cudaMemcpyAsync(new_dims_dev, new_dims.data(), ends.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(starts_dev, starts.data(), starts.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(steps_dev, steps.data(), steps.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(input_strides_dev, src_strides.data(),
                  dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);
  cudaMemcpyAsync(output_strides_dev, dst_strides.data(),
                  new_dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output_dtype,
      [=]<typename T>() {
        SliceBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev, num_dims,
            total_elements);
      },
      "CUDA SliceBackward");

  cudaFreeAsync(new_dims_dev, stream);
  core::RecordGradientScatter(*grad_output, *grad_input, "SliceBackward", true,
                              meta_bytes, "legacy_slice_backward");

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SLICE_KERNEL(SliceForward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackwardScatterAdd)
REGISTER_CUDA_SLICE_KERNEL(SliceBackwardFused)

#undef REGISTER_CUDA_SLICE_KERNEL
