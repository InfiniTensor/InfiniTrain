#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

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

template <typename T, int N>
struct __align__(sizeof(T) * N) RepeatAlignedVec {
  T val[N];
};

bool TryScaleRepeatLayout(const StridedIndex &layout, int vec_size,
                          StridedIndex *vec_layout) {
  if (layout.rank == 0) {
    *vec_layout = StridedIndex{};
    return true;
  }
  const int last = layout.rank - 1;
  if (layout.strides[last] != 1 || (layout.sizes[last] % vec_size) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((layout.strides[d] % vec_size) != 0) {
      return false;
    }
  }
  *vec_layout = layout;
  vec_layout->sizes[last] /= vec_size;
  if (vec_layout->use_fast_divmod) {
    vec_layout->divmod[last].Init(
        static_cast<uint32_t>(vec_layout->sizes[last]));
  }
  for (int d = 0; d < last; ++d) {
    vec_layout->strides[d] /= vec_size;
  }
  return true;
}

}  // namespace

template <typename T, int VecSize>
__global__ void RepeatInterleaveForwardVecKernel(
    const T *__restrict__ input, T *__restrict__ output, int64_t dim_size,
    int64_t inner_vecs, int64_t repeat, int64_t total_in_vecs,
    StridedIndex vec_layout, FastDivmod32 div_inner, FastDivmod32 div_dim,
    bool use_fast) {
  using VecT = RepeatAlignedVec<T, VecSize>;
  const int64_t in_vid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (in_vid >= total_in_vecs) {
    return;
  }
  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(in_vid), j_u);
    const uint32_t o_u = div_dim.Divmod(i, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = in_vid / inner_vecs;
    j = in_vid % inner_vecs;
    o = i / dim_size;
    di = i % dim_size;
  }
  const int64_t src_vid = vec_layout.Offset(in_vid);
  const VecT val = *reinterpret_cast<const VecT *>(input + src_vid * VecSize);
  int64_t out_vid = ((o * dim_size + di) * repeat) * inner_vecs + j;
  for (int64_t r = 0; r < repeat; ++r) {
    *reinterpret_cast<VecT *>(output + out_vid * VecSize) = val;
    out_vid += inner_vecs;
  }
}

template <typename T>
__global__ void RepeatInterleaveForwardContiguousKernel(
    const T *__restrict__ input, T *__restrict__ output, int64_t dim_size,
    int64_t inner, int64_t repeat, int64_t total, FastDivmod32 div_inner,
    FastDivmod32 div_repeat, FastDivmod32 div_dim, bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t r_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(idx), j_u);
    const uint32_t q = div_repeat.Divmod(i, r_u);
    (void)r_u;
    const uint32_t o_u = div_dim.Divmod(q, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = idx / inner;
    j = idx % inner;
    o = i / (dim_size * repeat);
    di = (i / repeat) % dim_size;
  }

  output[idx] = input[(o * dim_size + di) * inner + j];
}

template <typename T>
__global__ void RepeatInterleaveForwardKernel(
    const T *__restrict__ input, T *__restrict__ output, int64_t dim_size,
    int64_t inner, int64_t repeat, int64_t total, StridedIndex layout,
    FastDivmod32 div_inner, FastDivmod32 div_repeat, FastDivmod32 div_dim,
    bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t r_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(idx), j_u);
    const uint32_t q = div_repeat.Divmod(i, r_u);
    (void)r_u;
    const uint32_t o_u = div_dim.Divmod(q, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = idx / inner;
    j = idx % inner;
    o = i / (dim_size * repeat);
    di = (i / repeat) % dim_size;
  }

  output[idx] = input[layout.Offset((o * dim_size + di) * inner + j)];
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  auto source = input;
  const auto layout = PrepareStridedIndex(source, "RepeatInterleaveForward");
  const auto &input_dims = source->Dims();
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  CHECK_LE(dim_size, std::numeric_limits<int64_t>::max() / repeat);
  output_dims[dim] = dim_size * repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  const auto total_elements = static_cast<int64_t>(output->NumElements());
  if (total_elements == 0) {
    return output;
  }
  const int64_t total_in = static_cast<int64_t>(source->NumElements());

  constexpr int kThreadsPerBlock = 256;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(source->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        constexpr int kVec = (sizeof(T) <= 16) ? (16 / sizeof(T)) : 1;
        StridedIndex vec_layout;
        if constexpr ((std::is_same_v<T, float> ||
                       std::is_same_v<T, nv_bfloat16> ||
                       std::is_same_v<T, half>)&&kVec > 1) {
          if ((inner % kVec) == 0 &&
              reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(out_ptr) % 16 == 0 &&
              TryScaleRepeatLayout(layout, kVec, &vec_layout)) {
            const int64_t inner_vecs = inner / kVec;
            const int64_t total_in_vecs = total_in / kVec;
            const bool use_fast =
                total_in_vecs <= std::numeric_limits<uint32_t>::max() &&
                inner_vecs <= std::numeric_limits<uint32_t>::max() &&
                dim_size <= std::numeric_limits<uint32_t>::max();
            FastDivmod32 div_inner, div_dim;
            if (use_fast) {
              div_inner.Init(static_cast<uint32_t>(inner_vecs));
              div_dim.Init(static_cast<uint32_t>(dim_size));
            }
            const int num_blocks = static_cast<int>(
                (total_in_vecs + kThreadsPerBlock - 1) / kThreadsPerBlock);
            RepeatInterleaveForwardVecKernel<T, kVec>
                <<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
                    in_ptr, out_ptr, dim_size, inner_vecs, repeat,
                    total_in_vecs, vec_layout, div_inner, div_dim, use_fast);
            return;
          }
        }

        const bool use_fast =
            total_elements <= std::numeric_limits<uint32_t>::max() &&
            inner <= std::numeric_limits<uint32_t>::max() &&
            repeat <= std::numeric_limits<uint32_t>::max() &&
            dim_size <= std::numeric_limits<uint32_t>::max();
        FastDivmod32 div_inner, div_repeat, div_dim;
        if (use_fast) {
          div_inner.Init(static_cast<uint32_t>(inner));
          div_repeat.Init(static_cast<uint32_t>(repeat));
          div_dim.Init(static_cast<uint32_t>(dim_size));
        }
        const int num_blocks = static_cast<int>(
            (total_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
        if (layout.rank == 0) {
          RepeatInterleaveForwardContiguousKernel<<<
              num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
              in_ptr, out_ptr, dim_size, inner, repeat, total_elements,
              div_inner, div_repeat, div_dim, use_fast);
        } else {
          RepeatInterleaveForwardKernel<<<num_blocks, kThreadsPerBlock, 0,
                                          cuda_stream>>>(
              in_ptr, out_ptr, dim_size, inner, repeat, total_elements, layout,
              div_inner, div_repeat, div_dim, use_fast);
        }
      },
      "CUDA RepeatInterleaveForward");

  return output;
}

template <typename T, int VecSize>
__global__ void RepeatInterleaveBackwardVecKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t dim_size, int64_t inner_vecs, int64_t repeat,
    int64_t repeat_stride_vecs, int64_t total_vecs, StridedIndex vec_layout,
    FastDivmod32 div_inner, FastDivmod32 div_dim, bool use_fast) {
  using VecT = RepeatAlignedVec<T, VecSize>;
  const int64_t vid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vid >= total_vecs) {
    return;
  }
  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(vid), j_u);
    const uint32_t o_u = div_dim.Divmod(i, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = vid / inner_vecs;
    j = vid % inner_vecs;
    o = i / dim_size;
    di = i % dim_size;
  }
  int64_t out_vid =
      vec_layout.Offset(((o * dim_size + di) * repeat) * inner_vecs + j);
  VecT acc;
#pragma unroll
  for (int k = 0; k < VecSize; ++k) {
    acc.val[k] = T(0);
  }
  for (int64_t r = 0; r < repeat; ++r) {
    const VecT v =
        *reinterpret_cast<const VecT *>(grad_output + out_vid * VecSize);
#pragma unroll
    for (int k = 0; k < VecSize; ++k) {
      acc.val[k] += v.val[k];
    }
    out_vid += repeat_stride_vecs;
  }
  *reinterpret_cast<VecT *>(grad_input + vid * VecSize) = acc;
}

template <typename T>
__global__ void RepeatInterleaveBackwardContiguousKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t dim_size, int64_t inner, int64_t repeat, int64_t total,
    FastDivmod32 div_inner, FastDivmod32 div_dim, bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(idx), j_u);
    const uint32_t o_u = div_dim.Divmod(i, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = idx / inner;
    j = idx % inner;
    o = i / dim_size;
    di = i % dim_size;
  }

  int64_t out_off = ((o * dim_size + di) * repeat) * inner + j;
  T sum = T(0);
  for (int64_t r = 0; r < repeat; ++r) {
    sum += grad_output[out_off];
    out_off += inner;
  }
  grad_input[idx] = sum;
}

template <typename T>
__global__ void RepeatInterleaveBackwardTransposedLast2DKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t total_pairs, int64_t pair_stride, int64_t repeat,
    int64_t repeat_stride, int64_t M, int64_t N, int64_t go_n_stride) {
  constexpr int kTile = 16;
  __shared__ float tile[kTile][kTile + 1];

  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTile;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  for (int64_t pair = blockIdx.z; pair < total_pairs; pair += gridDim.z) {
    const int64_t m_in = m0 + tx;
    const int64_t n_in = n0 + ty;
    if (m_in < M && n_in < N) {
      int64_t go_off = pair * pair_stride + n_in * go_n_stride + m_in;
      float sum = 0.0f;
      for (int64_t r = 0; r < repeat; ++r) {
        sum += common::cuda::Cast<float>(grad_output[go_off]);
        go_off += repeat_stride;
      }
      tile[tx][ty] = sum;
    }
    __syncthreads();

    const int64_t n_out = n0 + tx;
    const int64_t m_out = m0 + ty;
    if (m_out < M && n_out < N) {
      grad_input[(pair * M + m_out) * N + n_out] =
          common::cuda::Cast<T>(tile[ty][tx]);
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t dim_size, int64_t inner, int64_t repeat, int64_t repeat_stride,
    int64_t total, StridedIndex layout, FastDivmod32 div_inner,
    FastDivmod32 div_dim, bool use_fast) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t o = 0;
  int64_t di = 0;
  int64_t j = 0;
  if (use_fast) {
    uint32_t j_u = 0;
    uint32_t di_u = 0;
    const uint32_t i = div_inner.Divmod(static_cast<uint32_t>(idx), j_u);
    const uint32_t o_u = div_dim.Divmod(i, di_u);
    o = o_u;
    di = di_u;
    j = j_u;
  } else {
    const int64_t i = idx / inner;
    j = idx % inner;
    o = i / dim_size;
    di = i % dim_size;
  }

  // Evaluate layout.Offset once for r == 0 and step by repeat_stride along dim.
  int64_t out_off = layout.Offset(((o * dim_size + di) * repeat) * inner + j);
  T sum = T(0);
  for (int64_t r = 0; r < repeat; ++r) {
    sum += grad_output[out_off];
    out_off += repeat_stride;
  }
  grad_input[idx] = sum;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const auto total_elements = static_cast<int64_t>(grad_input->NumElements());
  if (total_elements == 0) {
    return grad_input;
  }
  const int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);
  auto source = grad_output;
  const auto layout = PrepareStridedIndex(source, "RepeatInterleaveBackward");
  const int64_t repeat_stride = source->Strides()[dim];

  constexpr int kThreadsPerBlock = 256;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const auto *go_ptr = static_cast<const T *>(source->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        constexpr int kVec = (sizeof(T) <= 16) ? (16 / sizeof(T)) : 1;
        StridedIndex vec_layout;
        if constexpr ((std::is_same_v<T, float> ||
                       std::is_same_v<T, nv_bfloat16> ||
                       std::is_same_v<T, half>)&&kVec > 1) {
          if ((inner % kVec) == 0 && (repeat_stride % kVec) == 0 &&
              reinterpret_cast<uintptr_t>(go_ptr) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(gi_ptr) % 16 == 0 &&
              TryScaleRepeatLayout(layout, kVec, &vec_layout)) {
            const int64_t inner_vecs = inner / kVec;
            const int64_t total_vecs = total_elements / kVec;
            const int64_t repeat_stride_vecs = repeat_stride / kVec;
            const bool use_fast =
                total_vecs <= std::numeric_limits<uint32_t>::max() &&
                inner_vecs <= std::numeric_limits<uint32_t>::max() &&
                dim_size <= std::numeric_limits<uint32_t>::max();
            FastDivmod32 div_inner, div_dim;
            if (use_fast) {
              div_inner.Init(static_cast<uint32_t>(inner_vecs));
              div_dim.Init(static_cast<uint32_t>(dim_size));
            }
            const int num_blocks = static_cast<int>(
                (total_vecs + kThreadsPerBlock - 1) / kThreadsPerBlock);
            RepeatInterleaveBackwardVecKernel<T, kVec>
                <<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
                    go_ptr, gi_ptr, dim_size, inner_vecs, repeat,
                    repeat_stride_vecs, total_vecs, vec_layout, div_inner,
                    div_dim, use_fast);
            return;
          }
        }

        if constexpr (std::is_same_v<T, float> ||
                      std::is_same_v<T, nv_bfloat16> ||
                      std::is_same_v<T, half>) {
          const int ndim = static_cast<int>(input_dims.size());
          const auto &go_strides = source->Strides();
          if (ndim >= 3 && dim == ndim - 3 && go_strides[ndim - 2] == 1 &&
              go_strides[ndim - 1] > 1) {
            const int64_t M = input_dims[ndim - 2];
            const int64_t N = input_dims[ndim - 1];
            const int64_t pair_stride = repeat * repeat_stride;
            bool outer_linear = true;
            int64_t expected_stride = dim_size * pair_stride;
            int64_t total_pairs = dim_size;
            for (int k = static_cast<int>(dim) - 1; k >= 0; --k) {
              const int64_t dk = input_dims[k];
              total_pairs *= dk;
              if (dk > 1) {
                if (go_strides[k] != expected_stride) {
                  outer_linear = false;
                  break;
                }
                expected_stride *= dk;
              }
            }
            constexpr int kTile = 16;
            if (outer_linear && M >= 8 && N >= 8 && M <= 65535LL * kTile &&
                N <= 65535LL * kTile) {
              const dim3 block(kTile, kTile);
              const dim3 grid(
                  static_cast<unsigned int>((N + kTile - 1) / kTile),
                  static_cast<unsigned int>((M + kTile - 1) / kTile),
                  static_cast<unsigned int>(
                      std::min<int64_t>(total_pairs, 65535)));
              RepeatInterleaveBackwardTransposedLast2DKernel<T>
                  <<<grid, block, 0, cuda_stream>>>(
                      go_ptr, gi_ptr, total_pairs, pair_stride, repeat,
                      repeat_stride, M, N, go_strides[ndim - 1]);
              return;
            }
          }
        }

        const bool use_fast =
            total_elements <= std::numeric_limits<uint32_t>::max() &&
            inner <= std::numeric_limits<uint32_t>::max() &&
            dim_size <= std::numeric_limits<uint32_t>::max();
        FastDivmod32 div_inner, div_dim;
        if (use_fast) {
          div_inner.Init(static_cast<uint32_t>(inner));
          div_dim.Init(static_cast<uint32_t>(dim_size));
        }
        const int num_blocks = static_cast<int>(
            (total_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);
        if (layout.rank == 0) {
          RepeatInterleaveBackwardContiguousKernel<<<
              num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
              go_ptr, gi_ptr, dim_size, inner, repeat, total_elements,
              div_inner, div_dim, use_fast);
        } else {
          RepeatInterleaveBackwardKernel<<<num_blocks, kThreadsPerBlock, 0,
                                           cuda_stream>>>(
              go_ptr, gi_ptr, dim_size, inner, repeat, repeat_stride,
              total_elements, layout, div_inner, div_dim, use_fast);
        }
      },
      "CUDA RepeatInterleaveBackward");

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_TRANSFORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_TRANSFORM_KERNEL(TrilForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskForward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CUDA_TRANSFORM_KERNEL
