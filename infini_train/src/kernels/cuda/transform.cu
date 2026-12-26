#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"
#include "infini_train/src/tensor_view_options.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void TrilForwardKernel(const T *input, T *output, int rows, int cols,
                                  int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal >= 0) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TrilForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TrilForward");

  return output;
}

template <typename T>
__global__ void TrilBackwardKernel(const T *grad_output, T *grad_input,
                                   int rows, int cols, int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal >= 0) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int rows = grad_output->Dims()[0];
  int cols = grad_output->Dims()[1];

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        grad_input->Fill(0.0);
        TrilBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TrilBackward");

  return grad_input;
}

template <typename T>
__global__ void TriuForwardKernel(const T *input, T *output, int rows, int cols,
                                  int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal <= 0) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TriuForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TriuForward");

  return output;
}

template <typename T>
__global__ void TriuBackwardKernel(const T *grad_output, T *grad_input,
                                   int rows, int cols, int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal <= 0) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int rows = grad_output->Dims()[0];
  int cols = grad_output->Dims()[1];

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        grad_input->Fill(0.0);
        TriuBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TriuBackward");

  return grad_input;
}

template <typename T>
__global__ void TransposeForwardKernel(const T *input, T *output,
                                       const int64_t *in_dims,
                                       const int64_t *in_strides,
                                       const int64_t *out_strides, int64_t ndim,
                                       int64_t dim0, int64_t dim1,
                                       int64_t num_elements) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }

  int64_t remaining = idx;
  // TODO(zbl): assume ndim <= 8 here
  int64_t coords[8];

  // 1. decode coord from output index
  for (int i = 0; i < ndim; ++i) {
    coords[i] = remaining / out_strides[i];
    remaining %= out_strides[i];
  }

  // 2. swap the coordinates
  int64_t tmp = coords[dim0];
  coords[dim0] = coords[dim1];
  coords[dim1] = tmp;

  // 3. compute input flat index
  int64_t in_flat_idx = 0;
  for (int i = 0; i < ndim; ++i) {
    in_flat_idx += coords[i] * in_strides[i];
  }

  output[idx] = input[in_flat_idx];
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input,
                                         int64_t dim0, int64_t dim1) {
  // TODO(zbl): assume ndim <= 8 here
  CHECK_LE(input->Dims().size(), 8);
  dim0 = dim0 < 0 ? dim0 + input->Dims().size() : dim0;
  dim1 = dim1 < 0 ? dim1 + input->Dims().size() : dim1;
  CHECK(dim0 >= 0 && dim0 < input->Dims().size() && dim1 >= 0 &&
        dim1 < input->Dims().size());

  auto in_dims = input->Dims();
  std::vector<int64_t> out_dims = in_dims;
  std::swap(out_dims[dim0], out_dims[dim1]);

  auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(out_dims, dtype, input->GetDevice());
  int64_t ndim = in_dims.size();
  int64_t num_elements = output->NumElements();

  // compute strides of in_dims and out_dims
  std::vector<int64_t> in_strides(ndim, 1);
  std::vector<int64_t> out_strides(ndim, 1);
  for (int i = ndim - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
    out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  // Allocate device memory for dims and strides
  // TODO(zbl): avoid using cudaMalloc?
  int64_t *device_buffer;
  cudaMallocAsync(&device_buffer, 3 * ndim * sizeof(int64_t), stream);

  int64_t *in_dims_dev = device_buffer;
  int64_t *in_strides_dev = device_buffer + ndim;
  int64_t *out_strides_dev = device_buffer + 2 * ndim;

  std::vector<int64_t> host_buffer;
  host_buffer.insert(host_buffer.end(), in_dims.begin(), in_dims.end());
  host_buffer.insert(host_buffer.end(), in_strides.begin(), in_strides.end());
  host_buffer.insert(host_buffer.end(), out_strides.begin(), out_strides.end());

  cudaMemcpyAsync(device_buffer, host_buffer.data(), 3 * ndim * sizeof(int64_t),
                  cudaMemcpyHostToDevice, stream);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        output->Fill(0.0);
        TransposeForwardKernel<<<num_blocks, threads_per_block, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), in_dims_dev, in_strides_dev,
            out_strides_dev, ndim, dim0, dim1, num_elements);
      },
      "CUDA TransposeForward");

  cudaFreeAsync(device_buffer, stream);

  return output;
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

namespace {
enum class MaskMode { kLead, kTail };

static bool IsLeadMaskShape(const std::vector<int64_t> &in,
                            const std::vector<int64_t> &mk) {
  if (mk.empty() || in.empty()) {
    return false;
  }
  if (mk.size() > in.size()) {
    return false;
  }
  for (size_t d = 0; d < mk.size(); ++d) {
    if (!(mk[d] == in[d] || mk[d] == 1)) {
      return false;
    }
  }
  return true;
}

static bool IsTailMaskShape(const std::vector<int64_t> &in,
                            const std::vector<int64_t> &mk) {
  if (mk.size() > in.size()) {
    return false;
  }
  size_t k = mk.size();
  for (size_t i = 0; i < k; ++i) {
    int64_t in_dim = in[in.size() - k + i];
    int64_t mk_dim = mk[i];
    if (!(mk_dim == in_dim || mk_dim == 1)) {
      return false;
    }
  }
  return true;
}

static MaskMode DecideMaskMode(const std::vector<int64_t> &in,
                               const std::vector<int64_t> &mk) {
  bool lead = IsLeadMaskShape(in, mk);
  bool tail = IsTailMaskShape(in, mk);
  CHECK(lead || tail)
      << "Mask must align/broadcast to either leading or trailing axes.";
  // By default mask along tailing dims
  return tail ? MaskMode::kTail : MaskMode::kLead;
}
}  // namespace

template <typename T>
__global__ void MaskForwardKernel(const T *input, const T *mask, T *output,
                                  T value, int batch_size, int mask_size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < batch_size * mask_size) {
    output[i] = (mask[i % mask_size] == T(1)) ? value : input[i];
  }
}

template <typename T>
__global__ void MaskLeadsForwardKernel(const T *input, const T *mask, T *output,
                                       T value, int rows, int inner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * inner) {
    output[i] = (mask[i / inner] == T(1)) ? value : input[i];
  }
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  auto input_shape = input->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = input->Dtype();
  auto mask_casted =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));
  // TODO(zbl): support bool mask
  CHECK_EQ(static_cast<int>(dtype), static_cast<int>(mask_casted->Dtype()))
      << "For now, input/mask dtypes must match.";

  MaskMode mode = DecideMaskMode(input_shape, mask_shape);

  auto output =
      std::make_shared<Tensor>(input_shape, dtype, input->GetDevice());
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  int threads_per_block = 256;

  if (mode == MaskMode::kLead) {
    int64_t rows = mask->NumElements();
    int64_t inner = input->NumElements() / rows;
    int num_blocks = static_cast<int>(
        (input->NumElements() + threads_per_block - 1) / threads_per_block);

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          MaskLeadsForwardKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(mask_casted->DataPtr()),
                  static_cast<T *>(output->DataPtr()),
                  common::cuda::Cast<T>(value), rows, inner);
        },
        "CUDA MaskForward(rows)");
  } else {  // kTail
    int64_t mask_size = mask->NumElements();
    int64_t batch_size = input->NumElements() / mask_size;
    int num_blocks = static_cast<int>(
        (input->NumElements() + threads_per_block - 1) / threads_per_block);

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          MaskForwardKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(mask_casted->DataPtr()),
                  static_cast<T *>(output->DataPtr()),
                  common::cuda::Cast<T>(value), static_cast<int>(batch_size),
                  static_cast<int>(mask_size));
        },
        "CUDA MaskForward(tail)");
  }

  return output;
}

template <typename T>
__global__ void MaskBackwardKernel(const T *grad_output, const T *mask,
                                   T *grad_input, int batch_size,
                                   int mask_size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < batch_size * mask_size) {
    grad_input[i] = (mask[i % mask_size] == T(1)) ? T(0) : grad_output[i];
  }
}

template <typename T>
__global__ void MaskLeadsBackwardKernel(const T *grad_output, const T *mask,
                                        T *grad_input, int rows, int inner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * inner) {
    grad_input[i] = (mask[i / inner] == T(1)) ? T(0) : grad_output[i];
  }
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  auto output_shape = grad_output->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = grad_output->Dtype();
  auto mask_casted = std::make_shared<Tensor>(mask->To(dtype));

  MaskMode mode = DecideMaskMode(output_shape, mask_shape);

  auto grad_input =
      std::make_shared<Tensor>(output_shape, dtype, grad_output->GetDevice());
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  int threads_per_block = 256;

  if (mode == MaskMode::kLead) {
    int64_t rows = mask->NumElements();
    int64_t inner = grad_output->NumElements() / rows;
    int num_blocks =
        static_cast<int>((grad_output->NumElements() + threads_per_block - 1) /
                         threads_per_block);

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          grad_input->Fill(0.0);
          MaskLeadsBackwardKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(mask_casted->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), rows, inner);
        },
        "CUDA MaskBackward(rows)");
  } else {  // kTail
    int64_t mask_size = mask->NumElements();
    int64_t batch_size = grad_output->NumElements() / mask_size;
    int num_blocks =
        static_cast<int>((grad_output->NumElements() + threads_per_block - 1) /
                         threads_per_block);

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          grad_input->Fill(0.0);
          MaskBackwardKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(mask_casted->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()),
                  static_cast<int>(batch_size), static_cast<int>(mask_size));
        },
        "CUDA MaskBackward(tail)");
  }

  return grad_input;
}

namespace {

// RepeatKVHeads presents [batch, head, repeat, token, channel]. A block
// owns one row of the unexpanded tensor. Adjacent lanes handle channels.
bool CanRepeatRows(const Tensor &source, const std::vector<int64_t> &dims,
                   int64_t dim) {
  return view_options::RepeatRows() && dim == 2 && dims.size() == 5 &&
         dims[2] == 1 && dims[0] <= 65535 && dims[1] <= 65535 &&
         dims[3] <= 2147483647 && dims[4] >= 32 && dims[4] <= 256 &&
         dims[4] % 32 == 0 && source.Strides().back() == 1;
}

template <bool Backward, typename T>
__global__ void RepeatRowsKernel(const T *src, T *dst, int64_t repeat,
                                 int64_t batch_stride, int64_t head_stride,
                                 int64_t repeat_stride, int64_t token_stride) {
  const int64_t head =
      static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t head_size = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t offset = blockIdx.z * batch_stride + blockIdx.y * head_stride +
                         blockIdx.x * token_stride + threadIdx.x;
  if constexpr (Backward) {
    T sum = T(0);
    for (int64_t r = 0; r < repeat; ++r) {
      sum += src[offset + r * repeat_stride];
    }
    dst[head * head_size + row] = sum;
  } else {
    const T value = src[offset];
    for (int64_t r = 0; r < repeat; ++r) {
      dst[(head * repeat + r) * head_size + row] = value;
    }
  }
}

template <bool Backward, typename T>
void LaunchRepeatRows(const Tensor &src, Tensor &dst, int64_t repeat,
                      cudaStream_t stream) {
  const auto &dims = src.Dims();
  const auto &strides = src.Strides();
  const dim3 grid(dims[3], dims[1], dims[0]);
  RepeatRowsKernel<Backward><<<grid, dims[4], 0, stream>>>(
      static_cast<const T *>(src.DataPtr()), static_cast<T *>(dst.DataPtr()),
      repeat, strides[0], strides[1], strides[2], strides[3]);
}

}  // namespace

template <typename T>
__global__ void RepeatInterleaveForwardKernel(const T *input, T *output,
                                              int64_t total, int64_t inner,
                                              int64_t repeat,
                                              StridedIndex layout) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t src = (idx / inner / repeat) * inner + idx % inner;
  output[idx] = input[layout.Offset(src)];
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[dim] *= repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  const int64_t total_elements = output->NumElements();
  if (total_elements == 0) {
    return output;
  }
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (CanRepeatRows(*input, input_dims, dim)) {
          LaunchRepeatRows<false, T>(*input, *output, repeat, cuda_stream);
          return;
        }
        RepeatInterleaveForwardKernel<<<num_blocks, threads_per_block, 0,
                                        cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), total_elements, inner, repeat,
            MakeStridedIndex(*input));
      },
      "CUDA RepeatInterleaveForward");

  return output;
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(const T *grad_output,
                                               T *grad_input, int64_t total,
                                               int64_t inner, int64_t repeat,
                                               StridedIndex layout,
                                               int64_t repeat_stride) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  // Repetitions of one input element differ only along the repeated axis.
  const int64_t first = (idx / inner) * repeat * inner + idx % inner;
  const auto start = layout.Offset(first);
  T sum = T(0);
  for (int64_t r = 0; r < repeat; ++r) {
    sum += grad_output[start + r * repeat_stride];
  }
  grad_input[idx] = sum;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_elements = grad_input->NumElements();
  if (total_elements == 0) {
    return grad_input;
  }

  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t repeat = grad_output->Dims()[dim] / input_dims[dim];
  CHECK_EQ(grad_output->Dims()[dim], input_dims[dim] * repeat);
  int threads_per_block = 256;
  int num_blocks = (total_elements + threads_per_block - 1) / threads_per_block;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        // Both paths assign every input gradient exactly once.
        if (CanRepeatRows(*grad_output, input_dims, dim)) {
          LaunchRepeatRows<true, T>(*grad_output, *grad_input, repeat,
                                    cuda_stream);
          return;
        }
        RepeatInterleaveBackwardKernel<<<num_blocks, threads_per_block, 0,
                                         cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_elements, inner,
            repeat, MakeStridedIndex(*grad_output),
            grad_output->Strides()[dim]);
      },
      "CUDA RepeatInterleaveBackward");

  return grad_input;
}

REGISTER_KERNEL(Device::DeviceType::kCUDA, TrilForward, TrilForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, TrilBackward, TrilBackward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, TriuForward, TriuForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, TriuBackward, TriuBackward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, TransposeForward, TransposeForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, TransposeBackward, TransposeBackward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, MaskForward, MaskForward)
REGISTER_KERNEL(Device::DeviceType::kCUDA, MaskBackward, MaskBackward)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, RepeatInterleaveForward,
                            RepeatInterleaveForward, OperandLayout::kIndexed)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, RepeatInterleaveBackward,
                            RepeatInterleaveBackward, OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cuda
