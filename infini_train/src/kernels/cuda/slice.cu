#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/strided_helper.h"

namespace infini_train::kernels::cuda {

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input,
                                     const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends,
                                     const std::vector<int64_t> &steps) {
  const auto &dims = input->Dims();
  const auto &in_strides = input->Strides();
  if (starts.size() != dims.size() || ends.size() != dims.size() ||
      steps.size() != dims.size()) {
    throw std::invalid_argument(
        "SliceForward: starts/ends/steps rank mismatch");
  }

  std::vector<int64_t> new_dims(dims.size());
  std::vector<int64_t> new_strides(dims.size());
  int64_t elem_offset = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (steps[i] <= 0) {
      throw std::invalid_argument("SliceForward: step must be positive");
    }
    if (starts[i] < 0 || ends[i] > dims[i] || starts[i] > ends[i]) {
      throw std::out_of_range("SliceForward: slice bounds out of range");
    }
    new_dims[i] = (ends[i] - starts[i] + steps[i] - 1) / steps[i];
    new_strides[i] = in_strides[i] * steps[i];
    if (new_dims[i] > 0) {
      elem_offset += starts[i] * in_strides[i];
    }
  }
  const int64_t elem_size =
      static_cast<int64_t>(kDataTypeToSize.at(input->Dtype()));
  const int64_t byte_offset = elem_offset * elem_size;
  if (byte_offset < 0) {
    throw std::out_of_range("SliceForward: negative byte offset");
  }
  auto view = std::make_shared<Tensor>(*input, static_cast<size_t>(byte_offset),
                                       new_dims, new_strides);
  if (utils::StridedForceFallback()) {
    utils::StridedFeedback::Instance().RecordFallback(
        "CudaSlice", "force_contiguous_fallback", new_dims, new_strides);
    return view->Contiguous();
  }
  utils::StridedFeedback::Instance().RecordHit("CudaSlice", new_dims,
                                               new_strides);
  return view;
}

template <typename T>
__device__ __forceinline__ void ScatterSliceGradient(
    const T *grad_output, T *grad_input, const int64_t *starts,
    const int64_t *steps, const int64_t *in_strides,
    const int64_t *out_contig_strides, const int64_t *grad_strides,
    int num_dims, int64_t total_elements) {
  int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) {
    return;
  }

  int64_t rem = out_idx;
  int64_t in_index = 0;
  int64_t grad_offset = 0;
  for (int i = 0; i < num_dims; ++i) {
    int64_t idx = rem / out_contig_strides[i];
    rem %= out_contig_strides[i];
    in_index += (starts[i] + idx * steps[i]) * in_strides[i];
    grad_offset += idx * grad_strides[i];
  }
  grad_input[in_index] = grad_output[grad_offset];
}

template <typename T>
__global__ void SliceBackwardKernel(const T *grad_output, T *grad_input,
                                    const int64_t *new_dims,
                                    const int64_t *starts, const int64_t *steps,
                                    const int64_t *in_strides,
                                    const int64_t *out_contig_strides,
                                    const int64_t *grad_strides, int num_dims,
                                    int64_t total_elements) {
  ScatterSliceGradient(grad_output, grad_input, starts, steps, in_strides,
                       out_contig_strides, grad_strides, num_dims,
                       total_elements);
}

// QKV and rotary slices need at most four axes. Pass only the address
// calculation fields; do not allocate or upload a separate device buffer.
struct SliceIndexArgs {
  int64_t starts[4];
  int64_t steps[4];
  int64_t input[4];
  int64_t logical[4];
  int64_t gradient[4];
};

template <typename T>
__global__ void SliceBackwardInlineKernel(const T *grad_output, T *grad_input,
                                          SliceIndexArgs args, int num_dims,
                                          int64_t total_elements) {
  ScatterSliceGradient(grad_output, grad_input, args.starts, args.steps,
                       args.input, args.logical, args.gradient, num_dims,
                       total_elements);
}

std::shared_ptr<Tensor> SliceBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
    const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
  CHECK_EQ(starts.size(), ends.size());
  CHECK_EQ(starts.size(), steps.size());
  auto &dims = input->Dims();
  CHECK_EQ(starts.size(), dims.size());
  const int64_t num_dims = dims.size();

  std::vector<int64_t> new_dims;
  for (int i = 0; i < starts.size(); ++i) {
    CHECK_LE(starts[i], ends[i]);
    CHECK_GT(steps[i], 0);
    new_dims.push_back((ends[i] - starts[i] + steps[i] - 1) / steps[i]);
  }

  std::shared_ptr<Tensor> grad_out_c = grad_output;
  if (!grad_output->IsContiguous()) {
    if (utils::StridedForceFallback()) {
      grad_out_c = strided::EnsureContiguousWithFeedback(
          grad_output, "CudaSliceBackward", "force_contiguous_fallback");
    } else {
      utils::StridedFeedback::Instance().RecordHit(
          "CudaSliceBackward", grad_output->Dims(), grad_output->Strides());
    }
  }
  auto grad_output_dtype = grad_out_c->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output_dtype,
                                             grad_out_c->GetDevice());
  grad_input->Fill(0.0);

  std::vector<int64_t> src_strides(dims.size());
  int64_t stride = 1;
  for (int i = src_strides.size() - 1; i >= 0; --i) {
    src_strides[i] = stride;
    stride *= dims[i];
  }

  std::vector<int64_t> dst_contig_strides(new_dims.size());
  stride = 1;
  for (int i = dst_contig_strides.size() - 1; i >= 0; --i) {
    dst_contig_strides[i] = stride;
    stride *= new_dims[i];
  }
  const auto &grad_strides = grad_out_c->Strides();

  int64_t total_elements = stride;

  int64_t *new_dims_dev, *starts_dev, *steps_dev, *input_strides_dev,
      *output_contig_strides_dev, *grad_strides_dev;

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;

  if (num_dims == 3 || num_dims == 4) {
    if (total_elements == 0) {
      return grad_input;
    }
    SliceIndexArgs args{};
    for (int i = 0; i < num_dims; ++i) {
      args.starts[i] = starts[i];
      args.steps[i] = steps[i];
      args.input[i] = src_strides[i];
      args.logical[i] = dst_contig_strides[i];
      args.gradient[i] = grad_strides[i];
    }
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        grad_output_dtype,
        [=]<typename T>() {
          SliceBackwardInlineKernel<<<num_blocks, threads_per_block, 0,
                                      stream>>>(
              static_cast<const T *>(grad_out_c->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), args, num_dims,
              total_elements);
        },
        "CUDA SliceBackward");
    return grad_input;
  }

  cudaMallocAsync(&new_dims_dev,
                  (ends.size() + starts.size() + steps.size() + dims.size() +
                   2 * new_dims.size()) *
                      sizeof(int64_t),
                  stream);
  starts_dev = new_dims_dev + ends.size();
  steps_dev = starts_dev + starts.size();
  input_strides_dev = steps_dev + steps.size();
  output_contig_strides_dev = input_strides_dev + dims.size();
  grad_strides_dev = output_contig_strides_dev + new_dims.size();

  cudaMemcpyAsync(new_dims_dev, new_dims.data(), ends.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(starts_dev, starts.data(), starts.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(steps_dev, steps.data(), steps.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(input_strides_dev, src_strides.data(),
                  dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);
  cudaMemcpyAsync(output_contig_strides_dev, dst_contig_strides.data(),
                  new_dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);
  cudaMemcpyAsync(grad_strides_dev, grad_strides.data(),
                  new_dims.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  stream);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output_dtype,
      [=]<typename T>() {
        SliceBackwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(grad_out_c->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), new_dims_dev, starts_dev,
            steps_dev, input_strides_dev, output_contig_strides_dev,
            grad_strides_dev, num_dims, total_elements);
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
