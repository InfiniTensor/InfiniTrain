#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kMaxFastSliceDims = 8;
static_assert(kMaxFastSliceDims >= layout::kMaxFastStridedCopyRank);

// Passed by value in kernel arguments (constant memory) for <= 8D slices to
// avoid per-call cudaMallocAsync/H2D/cudaStreamSynchronize round-trips.
struct SliceMeta {
  int64_t new_dims[kMaxFastSliceDims]{};
  int64_t starts[kMaxFastSliceDims]{};
  int64_t steps[kMaxFastSliceDims]{};
  int64_t in_strides[kMaxFastSliceDims]{};
  int64_t out_strides[kMaxFastSliceDims]{};
  int num_dims = 0;
};

int ChooseSliceThreadsPerRow(int64_t work, int min_threads) {
  int tpr = min_threads;
  while (tpr < 256 && static_cast<int64_t>(tpr) < work) {
    tpr <<= 1;
  }
  return tpr;
}

template <typename T, bool kIsBackward>
__global__ void SliceInnerSpanKernel(const T *__restrict__ src,
                                     T *__restrict__ dst, SliceMeta meta,
                                     int64_t outer_rows, int64_t inner,
                                     int threads_per_row) {
  const int outer_dims = meta.num_dims - 1;
  const int64_t inner_start = meta.starts[outer_dims];
  const bool vec_len_ok = (inner * static_cast<int64_t>(sizeof(T))) % 16 == 0;
  const int64_t inner_vec =
      vec_len_ok ? (inner * static_cast<int64_t>(sizeof(T))) / 16 : 0;
  const int rows_per_block = blockDim.x / threads_per_row;
  const int row_in_block = threadIdx.x / threads_per_row;
  const int lane = threadIdx.x & (threads_per_row - 1);
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * rows_per_block;

  for (int64_t row =
           static_cast<int64_t>(blockIdx.x) * rows_per_block + row_in_block;
       row < outer_rows; row += row_stride) {
    int64_t rem = row;
    int64_t in_base = inner_start;
    int64_t out_base = kIsBackward ? 0 : row * inner;
    for (int d = outer_dims - 1; d >= 0; --d) {
      const int64_t c = rem % meta.new_dims[d];
      rem /= meta.new_dims[d];
      in_base += (meta.starts[d] + c * meta.steps[d]) * meta.in_strides[d];
      if constexpr (kIsBackward) {
        out_base += c * meta.out_strides[d];
      }
    }
    const T *s_ptr = kIsBackward ? (src + out_base) : (src + in_base);
    T *d_ptr = kIsBackward ? (dst + in_base) : (dst + out_base);

    const bool aligned = vec_len_ok && ((reinterpret_cast<uintptr_t>(s_ptr) |
                                         reinterpret_cast<uintptr_t>(d_ptr)) %
                                            16 ==
                                        0);
    if (aligned) {
      const uint4 *s_v = reinterpret_cast<const uint4 *>(s_ptr);
      uint4 *d_v = reinterpret_cast<uint4 *>(d_ptr);
      for (int64_t k = lane; k < inner_vec; k += threads_per_row) {
        d_v[k] = s_v[k];
      }
    } else {
      for (int64_t k = lane; k < inner; k += threads_per_row) {
        d_ptr[k] = s_ptr[k];
      }
    }
  }
}

template <typename T, bool kIsBackward>
__global__ void SliceFastKernel(const T *__restrict__ src, T *__restrict__ dst,
                                SliceMeta meta, int64_t total_elements) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t out_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       out_idx < total_elements; out_idx += stride) {
    int64_t in_index = 0;
    int64_t source = 0;
    int64_t rem = out_idx;
    for (int i = meta.num_dims - 1; i >= 0; --i) {
      const int64_t idx = i ? rem % meta.new_dims[i] : rem;
      if (i) {
        rem /= meta.new_dims[i];
      }
      in_index += (meta.starts[i] + idx * meta.steps[i]) * meta.in_strides[i];
      if constexpr (kIsBackward) {
        source += idx * meta.out_strides[i];
      }
    }
    if constexpr (kIsBackward) {
      dst[in_index] = src[source];
    } else {
      dst[out_idx] = src[in_index];
    }
  }
}

template <typename T>
__global__ void SliceForwardDynamicKernel(
    const T *input, T *output, const int64_t *new_dims, const int64_t *starts,
    const int64_t *steps, const int64_t *in_strides, const int64_t *out_strides,
    int num_dims, int64_t total_elements) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t out_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       out_idx < total_elements; out_idx += stride) {
    int64_t in_index = 0;
    for (int i = 0; i < num_dims; ++i) {
      int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
      in_index += (starts[i] + idx * steps[i]) * in_strides[i];
    }
    output[out_idx] = input[in_index];
  }
}

template <typename T>
__global__ void SliceBackwardDynamicKernel(
    const T *grad_output, T *grad_input, const int64_t *new_dims,
    const int64_t *starts, const int64_t *steps, const int64_t *in_strides,
    const int64_t *out_strides, int num_dims, int64_t total_elements) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t out_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       out_idx < total_elements; out_idx += stride) {
    int64_t in_index = 0;
    for (int i = 0; i < num_dims; ++i) {
      int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
      in_index += (starts[i] + idx * steps[i]) * in_strides[i];
    }
    grad_input[in_index] = grad_output[out_idx];
  }
}

}  // namespace

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  const int64_t num_dims = static_cast<int64_t>(dims.size());

  std::vector<int64_t> new_dims;
  new_dims.reserve(dims.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_LT(0, steps[i]);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }

  auto dtype = input->Dtype();
  auto new_tensor =
      std::make_shared<Tensor>(new_dims, dtype, input->GetDevice());
  const int64_t total_elements = new_tensor->NumElements();
  if (total_elements == 0) {
    return new_tensor;
  }

  std::vector<int64_t> src_strides(dims.size(), 1),
      dst_strides(new_dims.size(), 1);
  for (int64_t i = num_dims - 2; i >= 0; --i) {
    src_strides[i] = src_strides[i + 1] * dims[i + 1];
    dst_strides[i] = dst_strides[i + 1] * new_dims[i + 1];
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreads = 256;
  if (num_dims <= kMaxFastSliceDims) {
    SliceMeta meta;
    meta.num_dims = static_cast<int>(num_dims);
    for (int i = 0; i < meta.num_dims; ++i) {
      meta.new_dims[i] = new_dims[i];
      meta.starts[i] = starts[i];
      meta.steps[i] = steps[i];
      meta.in_strides[i] = src_strides[i];
      meta.out_strides[i] = dst_strides[i];
    }
    const bool inner_span = num_dims >= 1 && steps[num_dims - 1] == 1 &&
                            new_dims[num_dims - 1] >= 8;
    if (inner_span) {
      const int64_t inner = new_dims[num_dims - 1];
      const int64_t outer_rows = total_elements / inner;
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            const int64_t inner_bytes = inner * static_cast<int64_t>(sizeof(T));
            const bool vec_len_ok =
                (inner_bytes >= 16) && (inner_bytes % 16 == 0);
            const int64_t work = vec_len_ok ? (inner_bytes / 16) : inner;
            const int tpr = ChooseSliceThreadsPerRow(work, vec_len_ok ? 8 : 1);
            const int rows_per_block = kThreads / tpr;
            const int blocks = static_cast<int>(std::min<int64_t>(
                (outer_rows + rows_per_block - 1) / rows_per_block, 65535));
            SliceInnerSpanKernel<T, false><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(new_tensor->DataPtr()), meta, outer_rows,
                inner, tpr);
          },
          "CUDA SliceForward(inner_span)");
    } else {
      const int blocks = static_cast<int>(
          std::min<int64_t>((total_elements + kThreads - 1) / kThreads, 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            SliceFastKernel<T, false><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(new_tensor->DataPtr()), meta, total_elements);
          },
          "CUDA SliceForward(fast)");
    }
    return new_tensor;
  }

  int64_t *new_dims_dev = nullptr;
  CUDA_CHECK(
      cudaMallocAsync(&new_dims_dev, 5 * num_dims * sizeof(int64_t), stream));
  int64_t *starts_dev = new_dims_dev + num_dims;
  int64_t *steps_dev = starts_dev + num_dims;
  int64_t *input_strides_dev = steps_dev + num_dims;
  int64_t *output_strides_dev = input_strides_dev + num_dims;

  CUDA_CHECK(cudaMemcpyAsync(new_dims_dev, new_dims.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(starts_dev, starts.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(steps_dev, steps.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(input_strides_dev, src_strides.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(output_strides_dev, dst_strides.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));

  const int num_blocks = static_cast<int>(
      std::min<int64_t>((total_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        SliceForwardDynamicKernel<T><<<num_blocks, kThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(new_tensor->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev,
            static_cast<int>(num_dims), total_elements);
      },
      "CUDA SliceForward(dynamic)");

  CUDA_CHECK(cudaFreeAsync(new_dims_dev, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return new_tensor;
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  const int64_t num_dims = static_cast<int64_t>(dims.size());

  std::vector<int64_t> new_dims;
  new_dims.reserve(dims.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_LT(0, steps[i]);
    CHECK_GE(starts[i], 0);
    CHECK_LE(ends[i], dims[i]);
    const int64_t n = ends[i] - starts[i];
    new_dims.push_back(n == 0 ? 0 : 1 + (n - 1) / steps[i]);
  }
  CHECK(grad_output->Dims() == new_dims);

  auto grad_output_dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output_dtype,
                                             grad_output->GetDevice());
  if (grad_input->NumElements() > 0) {
    grad_input->Fill(0.0);
  }
  const int64_t total_elements = grad_output->NumElements();
  if (total_elements == 0) {
    return grad_input;
  }

  std::vector<int64_t> src_strides(dims.size(), 1),
      dst_strides(new_dims.size(), 1);
  for (int64_t i = num_dims - 2; i >= 0; --i) {
    src_strides[i] = src_strides[i + 1] * dims[i + 1];
    dst_strides[i] = dst_strides[i + 1] * new_dims[i + 1];
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreads = 256;
  if (num_dims <= kMaxFastSliceDims) {
    SliceMeta meta;
    meta.num_dims = static_cast<int>(num_dims);
    for (int i = 0; i < meta.num_dims; ++i) {
      meta.new_dims[i] = new_dims[i];
      meta.starts[i] = starts[i];
      meta.steps[i] = steps[i];
      meta.in_strides[i] = src_strides[i];
      // DataPtr already includes the gradient's storage offset. Source
      // strides may be padded, transposed or zero along a broadcast axis.
      meta.out_strides[i] = grad_output->Strides()[i];
    }
    const bool inner_span = num_dims >= 1 && steps.back() == 1 &&
                            grad_output->Strides().back() == 1 &&
                            new_dims.back() >= 8;
    if (inner_span) {
      const int64_t inner = new_dims[num_dims - 1];
      const int64_t outer_rows = total_elements / inner;
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          grad_output_dtype,
          [=]<typename T>() {
            const int64_t inner_bytes = inner * static_cast<int64_t>(sizeof(T));
            const bool vec_len_ok =
                (inner_bytes >= 16) && (inner_bytes % 16 == 0);
            const int64_t work = vec_len_ok ? (inner_bytes / 16) : inner;
            const int tpr = ChooseSliceThreadsPerRow(work, vec_len_ok ? 8 : 1);
            const int rows_per_block = kThreads / tpr;
            const int blocks = static_cast<int>(std::min<int64_t>(
                (outer_rows + rows_per_block - 1) / rows_per_block, 65535));
            SliceInnerSpanKernel<T, true><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), meta, outer_rows,
                inner, tpr);
          },
          "CUDA SliceBackward(inner_span)");
    } else {
      const int blocks = static_cast<int>(
          std::min<int64_t>((total_elements + kThreads - 1) / kThreads, 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          grad_output_dtype,
          [=]<typename T>() {
            SliceFastKernel<T, true><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), meta, total_elements);
          },
          "CUDA SliceBackward(fast)");
    }
    return grad_input;
  }

  int64_t *new_dims_dev = nullptr;
  CUDA_CHECK(
      cudaMallocAsync(&new_dims_dev, 5 * num_dims * sizeof(int64_t), stream));
  int64_t *starts_dev = new_dims_dev + num_dims;
  int64_t *steps_dev = starts_dev + num_dims;
  int64_t *input_strides_dev = steps_dev + num_dims;
  int64_t *output_strides_dev = input_strides_dev + num_dims;

  CUDA_CHECK(cudaMemcpyAsync(new_dims_dev, new_dims.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(starts_dev, starts.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(steps_dev, steps.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(input_strides_dev, src_strides.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(output_strides_dev, dst_strides.data(),
                             num_dims * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));

  const int num_blocks = static_cast<int>(
      std::min<int64_t>((total_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output_dtype,
      [=]<typename T>() {
        SliceBackwardDynamicKernel<T><<<num_blocks, kThreads, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev,
            static_cast<int>(num_dims), total_elements);
      },
      "CUDA SliceBackward(dynamic)");

  CUDA_CHECK(cudaFreeAsync(new_dims_dev, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SLICE_KERNEL(SliceForward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CUDA_SLICE_KERNEL
