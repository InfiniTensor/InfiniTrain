#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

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

template <typename T, bool Strided>
__global__ void RepeatInterleaveForwardKernel(const T *input, T *output,
                                              int64_t outer, int64_t dim_size,
                                              int64_t inner, int64_t repeat,
                                              StridedIterator<1> layout) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * repeat * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / (dim_size * repeat);
  int64_t di = (i / repeat) % dim_size;

  output[idx] = input[Strided ? layout.Offset((o * dim_size + di) * inner + j)
                              : (o * dim_size + di) * inner + j];
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  CHECK_LE(dim_size, std::numeric_limits<int64_t>::max() / repeat);
  output_dims[dim] = dim_size * repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  const auto total_elements = output->NumElements();
  if (total_elements == 0) return output;
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const bool strided = !input->IsContiguous();
  const auto layout = strided ? StridedIterator<1>::From(*input, {input.get()})
                              : StridedIterator<1>{};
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
        auto *src = static_cast<const T *>(input->DataPtr());
        auto *dst = static_cast<T *>(output->DataPtr());
        if (strided) {
          RepeatInterleaveForwardKernel<T, true>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  src, dst, outer, dim_size, inner, repeat, layout);
        } else {
          RepeatInterleaveForwardKernel<T, false>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  src, dst, outer, dim_size, inner, repeat, layout);
        }
      },
      "CUDA RepeatInterleaveForward");

  return output;
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(const T *grad_output,
                                               T *grad_input, int64_t outer,
                                               int64_t dim_size, int64_t inner,
                                               int64_t repeat,
                                               StridedIterator<1> outer_layout,
                                               int64_t repeat_stride) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / dim_size;
  int64_t di = i % dim_size;

  const auto first = (o * dim_size + di) * repeat * inner + j;
  const auto base = outer_layout.rank ? outer_layout.Offset(first) : first;
  using Acc = std::conditional_t<
      std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>, float, T>;
  Acc sum = Acc(0);
  for (int64_t r = 0; r < repeat; ++r) {
    sum += common::cuda::Cast<Acc>(grad_output[base + r * repeat_stride]);
  }
  grad_input[idx] = common::cuda::Cast<T>(sum);
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t dim_size = input_dims[dim];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  if (!grad_input->NumElements()) return grad_input;
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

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
        const auto layout =
            grad_output->IsContiguous()
                ? StridedIterator<1>{}
                : StridedIterator<1>::From(*grad_output, {grad_output.get()});
        RepeatInterleaveBackwardKernel<<<num_blocks, threads_per_block, 0,
                                         cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), outer, dim_size, inner,
            repeat, layout, grad_output->Strides()[dim]);
      },
      "CUDA RepeatInterleaveBackward");

  return grad_input;
}
// Each block produces one source element. Only expanded coordinates vary
// in the inner sum; all reductions accumulate in FP32 before one final cast.
template <typename T, int Threads>
__global__ void SumExpandedGradientKernel(const T *dy, T *dx,
                                          StridedIterator<1> outer,
                                          StridedIterator<1> reduced,
                                          size_t repeats, size_t rows) {
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage scratch;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = outer.Offset(row);
    float sum = 0.f;
    for (size_t r = threadIdx.x; r < repeats; r += Threads) {
      sum += common::cuda::Cast<float>(dy[base + reduced.Offset(r)]);
    }
    const float total = Reduce(scratch).Sum(sum);
    if (threadIdx.x == 0) dx[row] = common::cuda::Cast<T>(total);
    __syncthreads();
  }
}

std::shared_ptr<Tensor> SumExpandedGradient(std::shared_ptr<Tensor> grad,
                                            std::vector<int64_t> shape) {
  const auto device = grad->GetDevice();
  auto out = std::make_shared<Tensor>(shape, grad->Dtype(), device);
  const size_t rows = out->NumElements();
  CHECK_GT(rows, 0u);
  StridedIterator<1> outer, reduced;
  std::vector<int> axes;
  const auto padding = grad->Dims().size() - shape.size();
  for (size_t i = 0; i < grad->Dims().size(); ++i) {
    const auto size = i < padding ? 1 : shape[i - padding];
    if (size != grad->Dims()[i]) {
      axes.push_back(i);
    } else {
      CHECK(outer.Append(*grad, i, {grad.get()}));
    }
  }
  // Preserve the previous reduction order (smallest physical stride first).
  std::sort(axes.begin(), axes.end(), [&](int a, int b) {
    return grad->Strides()[a] > grad->Strides()[b];
  });
  for (auto axis : axes) {
    CHECK(reduced.Append(*grad, axis, {grad.get()}));
  }
  outer.narrow = outer.Fits32();
  reduced.narrow = reduced.Fits32();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr int threads = 128;
  core::cuda::DispatchCudaFunc<DataType::kBFLOAT16, DataType::kFLOAT16>(
      grad->Dtype(),
      [&]<typename T>() {
        SumExpandedGradientKernel<T, threads>
            <<<std::min<size_t>(rows, 65535), threads, 0, stream>>>(
                static_cast<const T *>(grad->DataPtr()),
                static_cast<T *>(out->DataPtr()), outer, reduced,
                grad->NumElements() / rows, rows);
      },
      "CUDA SumExpandedGradient");
  return out;
}

template <typename T>
__global__ void PackLastDimGradientKernel(T *output, const T *q, const T *k,
                                          const T *v, size_t elements,
                                          int64_t qw, int64_t kw, int64_t vw) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const size_t row = i / (qw + kw + vw);
  auto col = static_cast<int64_t>(i % (qw + kw + vw));
  if (col < qw) {
    output[i] = q ? q[row * qw + col] : T{};
  } else if ((col -= qw) < kw) {
    output[i] = k ? k[row * kw + col] : T{};
  } else {
    output[i] = v ? v[row * vw + col - kw] : T{};
  }
}

void PackQKVGradient(std::shared_ptr<Tensor> output,
                     std::vector<std::shared_ptr<Tensor>> grads,
                     std::array<int64_t, 3> widths) {
  const auto device = output->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const auto count = output->NumElements();
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      output->Dtype(),
      [&]<typename T>() {
        const auto data = [&](size_t index) {
          return index < grads.size() && grads[index]
                     ? static_cast<const T *>(grads[index]->DataPtr())
                     : nullptr;
        };
        PackLastDimGradientKernel<<<(count + 255) / 256, 256, 0, stream>>>(
            static_cast<T *>(output->DataPtr()), data(0), data(1), data(2),
            count, widths[0], widths[1], widths[2]);
      },
      "CUDA PackQKVGradient");
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_TRANSFORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_TRANSFORM_KERNEL(TrilForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskForward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(PackQKVGradient)
REGISTER_CUDA_TRANSFORM_KERNEL(SumExpandedGradient)

#undef REGISTER_CUDA_TRANSFORM_KERNEL
