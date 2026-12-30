#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxInlineSliceDims = 8;

struct SliceMeta {
  int num_dims = 0;
  bool use_fast_divmod = false;
  int64_t new_dims[kMaxInlineSliceDims] = {};
  int64_t starts[kMaxInlineSliceDims] = {};
  int64_t steps[kMaxInlineSliceDims] = {};
  int64_t in_strides[kMaxInlineSliceDims] = {};
  int64_t grad_strides[kMaxInlineSliceDims] = {};
  FastDivmod32 dim_divmod[kMaxInlineSliceDims] = {};
};

bool TryScaleSliceGradLayoutVec4(const StridedIndex &layout,
                                 StridedIndex *vec_layout) {
  if (layout.rank == 0) {
    *vec_layout = StridedIndex{};
    return true;
  }
  const int last = layout.rank - 1;
  if (layout.strides[last] != 1 || (layout.sizes[last] % 4) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((layout.strides[d] % 4) != 0) {
      return false;
    }
  }
  *vec_layout = layout;
  vec_layout->sizes[last] /= 4;
  if (vec_layout->use_fast_divmod) {
    vec_layout->divmod[last].Init(
        static_cast<uint32_t>(vec_layout->sizes[last]));
  }
  for (int d = 0; d < last; ++d) {
    vec_layout->strides[d] /= 4;
  }
  return true;
}

// Single-pass zero-fused 128-bit SliceBackward for full-length last-dim step==2
// slices (e.g. RoPE even/odd halves): eliminates separate cudaMemsetAsync and
// writes two coalesced float4s per loaded float4.
__global__ void SliceBackwardLastDimStep2FloatVec4Kernel(
    const float *__restrict__ grad_output, float *__restrict__ grad_input,
    int64_t total_vecs, int parity) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto *go4 = reinterpret_cast<const float4 *>(grad_output);
  auto *gi4 = reinterpret_cast<float4 *>(grad_input);
  for (int64_t vid =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    const float4 v = go4[vid];
    if (parity == 0) {
      gi4[vid * 2] = make_float4(v.x, 0.0f, v.y, 0.0f);
      gi4[vid * 2 + 1] = make_float4(v.z, 0.0f, v.w, 0.0f);
    } else {
      gi4[vid * 2] = make_float4(0.0f, v.x, 0.0f, v.y);
      gi4[vid * 2 + 1] = make_float4(0.0f, v.z, 0.0f, v.w);
    }
  }
}

// Single-pass zero-fused 128-bit SliceBackward for single-axis step==1 slices
// (e.g. Q/K/V Narrow along head dim): writes zeros outside [start_vec, end_vec)
// and copies float4 vectors inside, eliminating separate cudaMemsetAsync.
__global__ void SliceBackwardSingleAxisStep1FloatVec4Kernel(
    const float *__restrict__ grad_output, float *__restrict__ grad_input,
    int64_t total_in_vecs, int64_t in_vecs, int64_t out_vecs, int64_t start_vec,
    int64_t end_vec, StridedIndex go_vec_layout, FastDivmod32 div_in_vecs,
    bool use_fast) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto *go4 = reinterpret_cast<const float4 *>(grad_output);
  auto *gi4 = reinterpret_cast<float4 *>(grad_input);
  for (int64_t vid =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_in_vecs; vid += grid_stride) {
    int64_t row = 0;
    int64_t col_vec = 0;
    if (use_fast) {
      uint32_t col_u = 0;
      row = div_in_vecs.Divmod(static_cast<uint32_t>(vid), col_u);
      col_vec = col_u;
    } else {
      row = vid / in_vecs;
      col_vec = vid % in_vecs;
    }
    if (col_vec >= start_vec && col_vec < end_vec) {
      const int64_t go_vid = row * out_vecs + (col_vec - start_vec);
      const int64_t go_off =
          go_vec_layout.rank == 0 ? go_vid : go_vec_layout.Offset(go_vid);
      gi4[vid] = go4[go_off];
    } else {
      gi4[vid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
}

}  // namespace

template <typename T>
__global__ void SliceForwardInlineKernel(const T *__restrict__ input,
                                         T *__restrict__ output, SliceMeta meta,
                                         int64_t total_elements) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  if (meta.use_fast_divmod) {
    uint32_t rem = static_cast<uint32_t>(out_idx);
    for (int i = meta.num_dims - 1; i > 0; --i) {
      uint32_t coord = 0;
      rem = meta.dim_divmod[i].Divmod(rem, coord);
      in_index +=
          (meta.starts[i] + static_cast<int64_t>(coord) * meta.steps[i]) *
          meta.in_strides[i];
    }
    if (meta.num_dims > 0) {
      in_index += (meta.starts[0] + static_cast<int64_t>(rem) * meta.steps[0]) *
                  meta.in_strides[0];
    }
  } else {
    int64_t remaining = out_idx;
    for (int i = meta.num_dims - 1; i >= 0; --i) {
      const int64_t dim = meta.new_dims[i];
      const int64_t coord = remaining % dim;
      remaining /= dim;
      in_index += (meta.starts[i] + coord * meta.steps[i]) * meta.in_strides[i];
    }
  }
  output[out_idx] = input[in_index];
}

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
  const int64_t num_dims = static_cast<int64_t>(dims.size());

  std::vector<int64_t> new_dims;
  new_dims.reserve(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_LT(0, steps[i]);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }

  auto dtype = input->Dtype();
  auto new_tensor =
      std::make_shared<Tensor>(new_dims, dtype, input->GetDevice());

  const int64_t total_elements =
      static_cast<int64_t>(new_tensor->NumElements());
  if (total_elements == 0) {
    return new_tensor;
  }

  std::vector<int64_t> src_strides(dims.size(), 1);
  int64_t stride = 1;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreadsPerBlock = 256;
  const int num_blocks = static_cast<int>(
      (total_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);

  if (num_dims <= kMaxInlineSliceDims) {
    SliceMeta meta;
    meta.num_dims = static_cast<int>(num_dims);
    bool fast_ok = total_elements <= std::numeric_limits<uint32_t>::max();
    for (int i = 0; i < meta.num_dims; ++i) {
      meta.new_dims[i] = new_dims[i];
      meta.starts[i] = starts[i];
      meta.steps[i] = steps[i];
      meta.in_strides[i] = src_strides[i];
      if (new_dims[i] <= 0 ||
          new_dims[i] > std::numeric_limits<uint32_t>::max()) {
        fast_ok = false;
      } else {
        meta.dim_divmod[i].Init(static_cast<uint32_t>(new_dims[i]));
      }
    }
    meta.use_fast_divmod = fast_ok;
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          SliceForwardInlineKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(new_tensor->DataPtr()), meta, total_elements);
        },
        "CUDA SliceForward");
    return new_tensor;
  }

  std::vector<int64_t> dst_strides(new_dims.size(), 1);
  stride = 1;
  for (int i = static_cast<int>(new_dims.size()) - 1; i >= 0; --i) {
    dst_strides[i] = stride;
    stride *= new_dims[i];
  }

  int64_t *new_dims_dev = nullptr;
  cudaMallocAsync(&new_dims_dev,
                  (ends.size() + starts.size() + steps.size() + dims.size() +
                   new_dims.size()) *
                      sizeof(int64_t),
                  stream);
  int64_t *starts_dev = new_dims_dev + ends.size();
  int64_t *steps_dev = starts_dev + starts.size();
  int64_t *input_strides_dev = steps_dev + steps.size();
  int64_t *output_strides_dev = input_strides_dev + dims.size();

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

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        SliceForwardKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(new_tensor->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev,
            static_cast<int>(num_dims), total_elements);
      },
      "CUDA SliceForward");

  cudaFreeAsync(new_dims_dev, stream);

  return new_tensor;
}

template <typename T>
__global__ void SliceBackwardInlineKernel(const T *__restrict__ grad_output,
                                          T *__restrict__ grad_input,
                                          SliceMeta meta,
                                          int64_t total_elements) {
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  int64_t gradient_index = 0;
  if (meta.use_fast_divmod) {
    uint32_t rem = static_cast<uint32_t>(out_idx);
    for (int i = meta.num_dims - 1; i > 0; --i) {
      uint32_t coord = 0;
      rem = meta.dim_divmod[i].Divmod(rem, coord);
      const int64_t c = static_cast<int64_t>(coord);
      in_index += (meta.starts[i] + c * meta.steps[i]) * meta.in_strides[i];
      gradient_index += c * meta.grad_strides[i];
    }
    if (meta.num_dims > 0) {
      const int64_t c = static_cast<int64_t>(rem);
      in_index += (meta.starts[0] + c * meta.steps[0]) * meta.in_strides[0];
      gradient_index += c * meta.grad_strides[0];
    }
  } else {
    int64_t remaining = out_idx;
    for (int i = meta.num_dims - 1; i >= 0; --i) {
      const int64_t dim = meta.new_dims[i];
      const int64_t coord = remaining % dim;
      remaining /= dim;
      in_index += (meta.starts[i] + coord * meta.steps[i]) * meta.in_strides[i];
      gradient_index += coord * meta.grad_strides[i];
    }
  }
  grad_input[in_index] = grad_output[gradient_index];
}

template <typename T>
__global__ void SliceBackwardKernel(const T *grad_output, T *grad_input,
                                    const int64_t *new_dims,
                                    const int64_t *starts, const int64_t *steps,
                                    const int64_t *in_strides,
                                    const int64_t *out_strides,
                                    const int64_t *gradient_strides,
                                    int num_dims, int64_t total_elements) {
  int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t in_index = 0;
  int64_t gradient_index = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = (out_idx / out_strides[i]) % new_dims[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
    gradient_index += idx * gradient_strides[i];
  }
  grad_input[in_index] = grad_output[gradient_index];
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
  new_dims.reserve(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_LT(0, steps[i]);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }
  CHECK(grad_output->Dims() == new_dims);

  auto grad_output_dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output_dtype,
                                             grad_output->GetDevice());

  const int64_t total_elements =
      static_cast<int64_t>(grad_output->NumElements());
  if (total_elements == 0) {
    grad_input->Fill(0.0);
    return grad_input;
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  constexpr int kThreadsPerBlock = 256;

  if (grad_output_dtype == DataType::kFLOAT32 && num_dims >= 1 &&
      reinterpret_cast<uintptr_t>(grad_output->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0) {
    const int last = static_cast<int>(num_dims - 1);
    bool outer_full_to_last = true;
    for (int d = 0; d < last; ++d) {
      if (starts[d] != 0 || steps[d] != 1 || new_dims[d] != dims[d]) {
        outer_full_to_last = false;
        break;
      }
    }

    // Fast path 1: full-length last-dim step==2 (RoPE even/odd slices).
    if (outer_full_to_last && grad_output->IsContiguous() && steps[last] == 2 &&
        (starts[last] == 0 || starts[last] == 1) &&
        new_dims[last] * 2 == dims[last] && (total_elements % 4) == 0) {
      const int64_t total_vecs = total_elements / 4;
      const int num_blocks = static_cast<int>(std::min<int64_t>(
          (total_vecs + kThreadsPerBlock - 1) / kThreadsPerBlock, 65535));
      SliceBackwardLastDimStep2FloatVec4Kernel<<<num_blocks, kThreadsPerBlock,
                                                 0, stream>>>(
          static_cast<const float *>(grad_output->DataPtr()),
          static_cast<float *>(grad_input->DataPtr()), total_vecs,
          static_cast<int>(starts[last]));
      return grad_input;
    }

    // Fast path 2: single-axis step==1 slice (e.g. Q/K/V Narrow on head axis).
    int sliced_axis = -1;
    bool single_step1 = true;
    for (int d = 0; d < static_cast<int>(num_dims); ++d) {
      if (steps[d] != 1) {
        single_step1 = false;
        break;
      }
      if (starts[d] != 0 || new_dims[d] != dims[d]) {
        if (sliced_axis != -1) {
          single_step1 = false;
          break;
        }
        sliced_axis = d;
      }
    }
    if (single_step1) {
      if (sliced_axis == -1) {
        sliced_axis = last;
      }
      int64_t trailing = 1;
      for (int d = sliced_axis + 1; d < static_cast<int>(num_dims); ++d) {
        trailing *= dims[d];
      }
      const int64_t in_slice_elems = dims[sliced_axis] * trailing;
      const int64_t out_slice_elems = new_dims[sliced_axis] * trailing;
      const int64_t start_elems = starts[sliced_axis] * trailing;
      if ((in_slice_elems % 4) == 0 && (out_slice_elems % 4) == 0 &&
          (start_elems % 4) == 0) {
        auto go_src = grad_output;
        const auto go_layout = PrepareStridedIndex(go_src, "SliceBackward");
        StridedIndex go_vec_layout;
        if (reinterpret_cast<uintptr_t>(go_src->DataPtr()) % 16 == 0 &&
            TryScaleSliceGradLayoutVec4(go_layout, &go_vec_layout)) {
          const int64_t total_in_vecs =
              static_cast<int64_t>(grad_input->NumElements()) / 4;
          const int64_t in_vecs = in_slice_elems / 4;
          const int64_t out_vecs = out_slice_elems / 4;
          const int64_t start_vec = start_elems / 4;
          const int64_t end_vec = start_vec + out_vecs;
          const bool use_fast =
              total_in_vecs <= std::numeric_limits<uint32_t>::max() &&
              in_vecs <= std::numeric_limits<uint32_t>::max();
          FastDivmod32 div_in_vecs;
          if (use_fast) {
            div_in_vecs.Init(static_cast<uint32_t>(in_vecs));
          }
          const int num_blocks = static_cast<int>(std::min<int64_t>(
              (total_in_vecs + kThreadsPerBlock - 1) / kThreadsPerBlock,
              65535));
          SliceBackwardSingleAxisStep1FloatVec4Kernel<<<
              num_blocks, kThreadsPerBlock, 0, stream>>>(
              static_cast<const float *>(go_src->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()), total_in_vecs,
              in_vecs, out_vecs, start_vec, end_vec, go_vec_layout, div_in_vecs,
              use_fast);
          return grad_input;
        }
      }
    }
  }

  grad_input->Fill(0.0);

  std::vector<int64_t> src_strides(dims.size(), 1);
  int64_t stride = 1;
  for (int i = static_cast<int>(src_strides.size()) - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  const int num_blocks = static_cast<int>(
      (total_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);

  if (num_dims <= kMaxInlineSliceDims) {
    SliceMeta meta;
    meta.num_dims = static_cast<int>(num_dims);
    const auto &grad_strides = grad_output->Strides();
    bool fast_ok = total_elements <= std::numeric_limits<uint32_t>::max();
    for (int i = 0; i < meta.num_dims; ++i) {
      meta.new_dims[i] = new_dims[i];
      meta.starts[i] = starts[i];
      meta.steps[i] = steps[i];
      meta.in_strides[i] = src_strides[i];
      meta.grad_strides[i] = grad_strides[i];
      if (new_dims[i] <= 0 ||
          new_dims[i] > std::numeric_limits<uint32_t>::max()) {
        fast_ok = false;
      } else {
        meta.dim_divmod[i].Init(static_cast<uint32_t>(new_dims[i]));
      }
    }
    meta.use_fast_divmod = fast_ok;
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        grad_output_dtype,
        [=]<typename T>() {
          SliceBackwardInlineKernel<<<num_blocks, kThreadsPerBlock, 0,
                                      stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), meta, total_elements);
        },
        "CUDA SliceBackward");
    return grad_input;
  }

  std::vector<int64_t> dst_strides(new_dims.size(), 1);
  stride = 1;
  for (int i = static_cast<int>(dst_strides.size()) - 1; i >= 0; --i) {
    dst_strides[i] = stride;
    stride *= new_dims[i];
  }

  int64_t *new_dims_dev = nullptr;
  cudaMallocAsync(&new_dims_dev,
                  (ends.size() + starts.size() + steps.size() + dims.size() +
                   2 * new_dims.size()) *
                      sizeof(int64_t),
                  stream);
  int64_t *starts_dev = new_dims_dev + ends.size();
  int64_t *steps_dev = starts_dev + starts.size();
  int64_t *input_strides_dev = steps_dev + steps.size();
  int64_t *output_strides_dev = input_strides_dev + dims.size();
  int64_t *gradient_strides_dev = output_strides_dev + new_dims.size();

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
  cudaMemcpyAsync(gradient_strides_dev, grad_output->Strides().data(),
                  new_dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output_dtype,
      [=]<typename T>() {
        SliceBackwardKernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_strides_dev,
            gradient_strides_dev, static_cast<int>(num_dims), total_elements);
      },
      "CUDA SliceBackward");

  cudaFreeAsync(new_dims_dev, stream);

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SLICE_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SLICE_KERNEL(SliceForward)
REGISTER_CUDA_SLICE_KERNEL(SliceBackward)

#undef REGISTER_CUDA_SLICE_KERNEL
