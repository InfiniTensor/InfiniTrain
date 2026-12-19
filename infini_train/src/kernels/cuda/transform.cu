#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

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

constexpr int kMaxMaskStridedDims = 8;

struct MaskStrideMeta {
  int ndim = 0;
  int64_t dims[kMaxMaskStridedDims] = {};
  int64_t in_strides[kMaxMaskStridedDims] = {};
  int64_t mk_strides[kMaxMaskStridedDims] = {};
};

MaskStrideMeta BuildMaskStrideMeta(const std::vector<int64_t> &dims,
                                   const std::vector<int64_t> &in_strides,
                                   const std::vector<int64_t> &mk_strides) {
  MaskStrideMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = dims[i];
    meta.in_strides[i] = in_strides[i];
    meta.mk_strides[i] = mk_strides[i];
  }
  return meta;
}

std::vector<int64_t> ComputeMaskBroadcastStrides(
    const std::vector<int64_t> &in_dims, const std::vector<int64_t> &mk_dims,
    const std::vector<int64_t> &mk_strides, MaskMode mode) {
  if (mode == MaskMode::kTail) {
    return ComputeBroadcastStrides(mk_dims, mk_strides, in_dims);
  }
  std::vector<int64_t> bcast_strides(in_dims.size(), 0);
  for (size_t d = 0; d < mk_dims.size(); ++d) {
    bcast_strides[d] = (mk_dims[d] == 1 && in_dims[d] > 1) ? 0 : mk_strides[d];
  }
  return bcast_strides;
}
template <typename T, int N>
struct __align__(sizeof(T) * N) MaskAlignedVec {
  T val[N];
};

inline bool MaskPtrAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

inline dim3 PickMask2DBlock(int64_t cols) {
  if (cols >= 256) {
    for (int tx : {256, 128, 64, 32}) {
      if ((cols % tx) == 0) {
        return dim3(tx, 256 / tx);
      }
    }
    return dim3(256, 1);
  }
  int tx = 4;
  while (tx < 256 && tx < cols) {
    tx <<= 1;
  }
  return dim3(tx, 256 / tx);
}

inline bool IsTrueTailMaskBroadcast(const CoalescedLayout &coalesced,
                                    int64_t numel, int64_t mask_size) {
  if (mask_size == numel || mask_size == 1) {
    return true;
  }
  return coalesced.dims.size() == 2 && coalesced.dims[1] == mask_size &&
         coalesced.strides_list[1][0] == 0 && coalesced.strides_list[1][1] == 1;
}
}  // namespace

template <typename T>
__global__ void MaskForwardKernel(const T *__restrict__ input,
                                  const T *__restrict__ mask,
                                  T *__restrict__ output, T value,
                                  int64_t batch_size, int64_t mask_size) {
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t batch_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t c_start =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t b_start =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  for (int64_t c = c_start; c < mask_size; c += col_step) {
    const bool is_masked = (mask[c] == T(1));
    for (int64_t b = b_start; b < batch_size; b += batch_step) {
      const int64_t off = b * mask_size + c;
      output[off] = is_masked ? value : input[off];
    }
  }
}

template <typename T, typename MaskT, int kVec>
__global__ void MaskTailVecKernel(const T *__restrict__ input,
                                  const MaskT *__restrict__ mask,
                                  T *__restrict__ output, T value,
                                  int64_t batch_size, int64_t mask_size) {
  static_assert(kVec >= 1 && kVec <= 16, "kVec must be in [1, 16]");
  using VecT = MaskAlignedVec<T, kVec>;
  const int64_t mask_vecs = mask_size / kVec;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t batch_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t vc_start =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t b_start =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const T one = T(1);
  for (int64_t vc = vc_start; vc < mask_vecs; vc += col_step) {
    const int64_t col = vc * kVec;
    uint32_t mask_bits = 0U;
    if constexpr (std::is_same_v<MaskT, T>) {
      const auto m_vec = *reinterpret_cast<const VecT *>(mask + col);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        if (m_vec.val[i] == one) {
          mask_bits |= (1U << i);
        }
      }
    } else {
      static_assert(std::is_same_v<MaskT, float> && kVec == 8,
                    "Mixed-dtype MaskTailVecKernel expects float mask, kVec=8");
      const auto m0 =
          *reinterpret_cast<const MaskAlignedVec<float, 4> *>(mask + col);
      const auto m1 =
          *reinterpret_cast<const MaskAlignedVec<float, 4> *>(mask + col + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (common::cuda::Cast<T>(m0.val[i]) == one) {
          mask_bits |= (1U << i);
        }
        if (common::cuda::Cast<T>(m1.val[i]) == one) {
          mask_bits |= (1U << (i + 4));
        }
      }
    }
    for (int64_t b = b_start; b < batch_size; b += batch_step) {
      const int64_t off = b * mask_size + col;
      auto v = *reinterpret_cast<const VecT *>(input + off);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        if ((mask_bits & (1U << i)) != 0U) {
          v.val[i] = value;
        }
      }
      *reinterpret_cast<VecT *>(output + off) = v;
    }
  }
}

namespace {
inline void PickMaskTailLaunch(int64_t work_cols, int64_t batch_size,
                               dim3 *grid_out, dim3 *block_out) {
  const dim3 block = PickMask2DBlock(work_cols);
  const int64_t gx = std::min<int64_t>(CEIL_DIV(work_cols, block.x), 65535);
  int64_t gy = CEIL_DIV(batch_size, block.y);
  if (batch_size >= 64 && gx * gy > 1024) {
    gy = std::max<int64_t>(CEIL_DIV(1024, gx), CEIL_DIV(gy, 4));
  }
  gy = std::min<int64_t>(gy, 65535);
  *block_out = block;
  *grid_out =
      dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
}

template <typename T>
void LaunchMaskTailSameDtype(const T *input, const T *mask, T *output, T value,
                             int64_t batch_size, int64_t mask_size,
                             cudaStream_t stream) {
  static_assert(16 % sizeof(T) == 0, "Mask element size must divide 16");
  constexpr int kVec = static_cast<int>(16 / sizeof(T));
  if (mask_size >= kVec && (mask_size % kVec) == 0 && MaskPtrAligned16(input) &&
      MaskPtrAligned16(mask) && MaskPtrAligned16(output)) {
    dim3 grid;
    dim3 block;
    PickMaskTailLaunch(mask_size / kVec, batch_size, &grid, &block);
    MaskTailVecKernel<T, T, kVec><<<grid, block, 0, stream>>>(
        input, mask, output, value, batch_size, mask_size);
    return;
  }
  dim3 grid;
  dim3 block;
  PickMaskTailLaunch(mask_size, batch_size, &grid, &block);
  MaskForwardKernel<T><<<grid, block, 0, stream>>>(input, mask, output, value,
                                                   batch_size, mask_size);
}
}  // namespace

template <typename T>
__global__ void MaskLeadsForwardKernel(const T *input, const T *mask, T *output,
                                       T value, int rows, int inner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * inner) {
    output[i] = (mask[i / inner] == T(1)) ? value : input[i];
  }
}

template <typename T>
__global__ void MaskStridedForwardKernel(const T *__restrict__ input,
                                         const T *__restrict__ mask,
                                         T *__restrict__ output, T value,
                                         int64_t numel, MaskStrideMeta meta) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += grid_stride) {
    int64_t rem = i;
    int64_t in_off = 0;
    int64_t mk_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      in_off += coord * meta.in_strides[d];
      mk_off += coord * meta.mk_strides[d];
    }
    output[i] = (mask[mk_off] == T(1)) ? value : input[in_off];
  }
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  auto input_shape = input->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = input->Dtype();
  MaskMode mode = DecideMaskMode(input_shape, mask_shape);

  auto output =
      std::make_shared<Tensor>(input_shape, dtype, input->GetDevice());
  const int64_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // Inline-cast FP32 masks for contiguous aligned 16-bit floating tail masks
  // to avoid allocating a temporary tensor and launching a Cast kernel.
  if (mode == MaskMode::kTail && mask->Dtype() == DataType::kFLOAT32 &&
      (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16) &&
      input->IsContiguous() && mask->IsContiguous()) {
    const int64_t mask_size = mask->NumElements();
    if (mask_size >= 8 && (mask_size % 8) == 0 &&
        MaskPtrAligned16(input->DataPtr()) &&
        MaskPtrAligned16(mask->DataPtr()) &&
        MaskPtrAligned16(output->DataPtr())) {
      const auto raw_mk_strides = ComputeMaskBroadcastStrides(
          input_shape, mask_shape, mask->Strides(), mode);
      const auto raw_coalesced =
          CoalesceDimensions(input_shape, {input->Strides(), raw_mk_strides});
      if (IsTrueTailMaskBroadcast(raw_coalesced, numel, mask_size)) {
        const int64_t batch_size = numel / mask_size;
        dim3 grid;
        dim3 block;
        PickMaskTailLaunch(mask_size / 8, batch_size, &grid, &block);
        if (dtype == DataType::kBFLOAT16) {
          MaskTailVecKernel<__nv_bfloat16, float, 8>
              <<<grid, block, 0, cuda_stream>>>(
                  static_cast<const __nv_bfloat16 *>(input->DataPtr()),
                  static_cast<const float *>(mask->DataPtr()),
                  static_cast<__nv_bfloat16 *>(output->DataPtr()),
                  common::cuda::Cast<__nv_bfloat16>(value), batch_size,
                  mask_size);
        } else {
          MaskTailVecKernel<__half, float, 8><<<grid, block, 0, cuda_stream>>>(
              static_cast<const __half *>(input->DataPtr()),
              static_cast<const float *>(mask->DataPtr()),
              static_cast<__half *>(output->DataPtr()),
              common::cuda::Cast<__half>(value), batch_size, mask_size);
        }
        return output;
      }
    }
  }

  auto mask_casted =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));
  // TODO(zbl): support bool mask
  CHECK_EQ(static_cast<int>(dtype), static_cast<int>(mask_casted->Dtype()))
      << "For now, input/mask dtypes must match.";

  int threads_per_block = 256;
  const auto mk_bcast_strides = ComputeMaskBroadcastStrides(
      input_shape, mask_shape, mask_casted->Strides(), mode);
  const auto coalesced =
      CoalesceDimensions(input_shape, {input->Strides(), mk_bcast_strides});

  const bool fast_contig =
      input->IsContiguous() && mask_casted->IsContiguous() &&
      coalesced.dims.size() <= 2 &&
      (mode != MaskMode::kTail ||
       IsTrueTailMaskBroadcast(coalesced, numel, mask_casted->NumElements()));
  if (!fast_contig) {
    auto in_ref = input;
    auto mk_ref = mask_casted;
    auto active_coalesced = coalesced;
    if (active_coalesced.dims.size() >
        static_cast<size_t>(kMaxMaskStridedDims)) {
      in_ref = in_ref->EnsureContiguous("MaskForward",
                                        FallbackReason::kUnsupportedRank);
      mk_ref = mk_ref->EnsureContiguous("MaskForward",
                                        FallbackReason::kUnsupportedRank);
      const auto fallback_mk_strides = ComputeMaskBroadcastStrides(
          input_shape, mask_shape, mk_ref->Strides(), mode);
      active_coalesced = CoalesceDimensions(
          input_shape, {in_ref->Strides(), fallback_mk_strides});
    }
    if (active_coalesced.dims.size() <=
        static_cast<size_t>(kMaxMaskStridedDims)) {
      const MaskStrideMeta meta = BuildMaskStrideMeta(
          active_coalesced.dims, active_coalesced.strides_list[0],
          active_coalesced.strides_list[1]);
      const int num_blocks = static_cast<int>(std::min<int64_t>(
          (numel + threads_per_block - 1) / threads_per_block, 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            MaskStridedForwardKernel<T>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    static_cast<const T *>(in_ref->DataPtr()),
                    static_cast<const T *>(mk_ref->DataPtr()),
                    static_cast<T *>(output->DataPtr()),
                    common::cuda::Cast<T>(value), numel, meta);
          },
          "CUDA MaskForward(strided)");
      return output;
    }
  }

  if (mode == MaskMode::kLead) {
    int64_t rows = mask->NumElements();
    int64_t inner = numel / rows;
    int num_blocks =
        static_cast<int>((numel + threads_per_block - 1) / threads_per_block);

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
    int64_t batch_size = numel / mask_size;

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          LaunchMaskTailSameDtype<T>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(mask_casted->DataPtr()),
              static_cast<T *>(output->DataPtr()), common::cuda::Cast<T>(value),
              batch_size, mask_size, cuda_stream);
        },
        "CUDA MaskForward(tail)");
  }

  return output;
}

template <typename T>
__global__ void MaskLeadsBackwardKernel(const T *grad_output, const T *mask,
                                        T *grad_input, int rows, int inner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * inner) {
    grad_input[i] = (mask[i / inner] == T(1)) ? T(0) : grad_output[i];
  }
}

template <typename T>
__global__ void MaskStridedBackwardKernel(const T *__restrict__ grad_output,
                                          const T *__restrict__ mask,
                                          T *__restrict__ grad_input,
                                          int64_t numel, MaskStrideMeta meta) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += grid_stride) {
    int64_t rem = i;
    int64_t go_off = 0;
    int64_t mk_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      go_off += coord * meta.in_strides[d];
      mk_off += coord * meta.mk_strides[d];
    }
    grad_input[i] = (mask[mk_off] == T(1)) ? T(0) : grad_output[go_off];
  }
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  auto output_shape = grad_output->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = grad_output->Dtype();
  auto mask_casted =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));

  MaskMode mode = DecideMaskMode(output_shape, mask_shape);

  auto grad_input =
      std::make_shared<Tensor>(output_shape, dtype, grad_output->GetDevice());
  const int64_t numel = grad_output->NumElements();
  if (numel == 0) {
    return grad_input;
  }
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  int threads_per_block = 256;
  const auto mk_bcast_strides = ComputeMaskBroadcastStrides(
      output_shape, mask_shape, mask_casted->Strides(), mode);
  const auto coalesced = CoalesceDimensions(
      output_shape, {grad_output->Strides(), mk_bcast_strides});

  const bool fast_contig =
      grad_output->IsContiguous() && mask_casted->IsContiguous() &&
      coalesced.dims.size() <= 2 &&
      (mode != MaskMode::kTail ||
       IsTrueTailMaskBroadcast(coalesced, numel, mask_casted->NumElements()));
  if (!fast_contig) {
    auto go_ref = grad_output;
    auto mk_ref = mask_casted;
    auto active_coalesced = coalesced;
    if (active_coalesced.dims.size() >
        static_cast<size_t>(kMaxMaskStridedDims)) {
      go_ref = go_ref->EnsureContiguous("MaskBackward",
                                        FallbackReason::kUnsupportedRank);
      mk_ref = mk_ref->EnsureContiguous("MaskBackward",
                                        FallbackReason::kUnsupportedRank);
      const auto fallback_mk_strides = ComputeMaskBroadcastStrides(
          output_shape, mask_shape, mk_ref->Strides(), mode);
      active_coalesced = CoalesceDimensions(
          output_shape, {go_ref->Strides(), fallback_mk_strides});
    }
    if (active_coalesced.dims.size() <=
        static_cast<size_t>(kMaxMaskStridedDims)) {
      const MaskStrideMeta meta = BuildMaskStrideMeta(
          active_coalesced.dims, active_coalesced.strides_list[0],
          active_coalesced.strides_list[1]);
      const int num_blocks = static_cast<int>(std::min<int64_t>(
          (numel + threads_per_block - 1) / threads_per_block, 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
          dtype,
          [=]<typename T>() {
            MaskStridedBackwardKernel<T>
                <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                    static_cast<const T *>(go_ref->DataPtr()),
                    static_cast<const T *>(mk_ref->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), numel, meta);
          },
          "CUDA MaskBackward(strided)");
      return grad_input;
    }
  }

  if (mode == MaskMode::kLead) {
    int64_t rows = mask->NumElements();
    int64_t inner = numel / rows;
    int num_blocks =
        static_cast<int>((numel + threads_per_block - 1) / threads_per_block);

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          MaskLeadsBackwardKernel<T>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(mask_casted->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), rows, inner);
        },
        "CUDA MaskBackward(rows)");
  } else {  // kTail
    int64_t mask_size = mask->NumElements();
    int64_t batch_size = numel / mask_size;

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          LaunchMaskTailSameDtype<T>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(mask_casted->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), T(0), batch_size,
              mask_size, cuda_stream);
        },
        "CUDA MaskBackward(tail)");
  }

  return grad_input;
}

template <typename T>
__global__ void RepeatInterleaveForwardKernel(const T *input, T *output,
                                              int64_t outer, int64_t dim_size,
                                              int64_t inner, int64_t repeat) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * repeat * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / (dim_size * repeat);
  int64_t di = (i / repeat) % dim_size;

  output[idx] = input[(o * dim_size + di) * inner + j];
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                      std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  output_dims[dim] = dim_size * repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  int64_t total_elements = outer * dim_size * repeat * inner;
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
        RepeatInterleaveForwardKernel<<<num_blocks, threads_per_block, 0,
                                        cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), outer, dim_size, inner,
            repeat);
      },
      "CUDA RepeatInterleaveForward");

  return output;
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(const T *grad_output,
                                               T *grad_input, int64_t outer,
                                               int64_t dim_size, int64_t inner,
                                               int64_t repeat) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / dim_size;
  int64_t di = i % dim_size;

  T sum = T(0);
  for (int64_t r = 0; r < repeat; ++r) {
    int64_t out_idx = ((o * dim_size * repeat + di * repeat + r) * inner) + j;
    sum += grad_output[out_idx];
  }
  grad_input[idx] = sum;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, 1,
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), 1,
                      std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  int64_t total_elements = outer * dim_size * inner;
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
        grad_input->Fill(0.0);
        RepeatInterleaveBackwardKernel<<<num_blocks, threads_per_block, 0,
                                         cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), outer, dim_size, inner,
            repeat);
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
