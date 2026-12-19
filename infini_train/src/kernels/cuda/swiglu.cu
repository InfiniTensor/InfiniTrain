#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;

constexpr int64_t kMaxSwiGLUGrid = 65535;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAlignedTo(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0ULL;
}

inline dim3 Pick2DBlock(int64_t cols) {
  if (cols > 256) {
    int best_tx = 256;
    int64_t best_waste = CEIL_DIV(cols, 256) * 256 - cols;
    for (int tx : {128, 64, 32}) {
      const int64_t waste = CEIL_DIV(cols, tx) * tx - cols;
      if (waste < best_waste) {
        best_waste = waste;
        best_tx = tx;
        if (waste == 0) {
          break;
        }
      }
    }
    return dim3(best_tx, 256 / best_tx);
  }
  int tx = 4;
  while (tx < 256 && tx < cols) {
    tx <<= 1;
  }
  return dim3(tx, 256 / tx);
}

inline dim3 PickSwiGLUGrid(int64_t cols, int64_t rows, dim3 block) {
  const int64_t gx = std::min<int64_t>(CEIL_DIV(cols, block.x), kMaxSwiGLUGrid);
  int64_t gy = CEIL_DIV(rows, block.y);
  if (rows >= 1024 && gx * CEIL_DIV(gy, 4) >= 1024) {
    gy = CEIL_DIV(gy, 4);
  }
  gy = std::min<int64_t>(gy, kMaxSwiGLUGrid);
  return dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
}

__device__ __forceinline__ float FastSigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

template <typename T, int kVec>
__device__ __forceinline__ void LoadFloatVec(const T *ptr, float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
      const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void StoreFloatVec(T *ptr, const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      AlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v;
    } else {
      AlignedVec<float, 4> v0;
      AlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else {
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
  }
}

template <typename T>
__global__ void SwiGLUForwardKernel(T *__restrict__ output,
                                    const T *__restrict__ input, int64_t rows,
                                    int64_t hidden) {
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row =
           static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < rows; row += row_step) {
    const T *gate_row = input + row * 2 * hidden;
    const T *up_row = gate_row + hidden;
    T *out_row = output + row * hidden;
    for (int64_t col =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < hidden; col += col_step) {
      const float gate = Cast<float>(gate_row[col]);
      const float up = Cast<float>(up_row[col]);
      out_row[col] = Cast<T>(up * gate * FastSigmoid(gate));
    }
  }
}

template <typename T, int kVec>
__global__ void SwiGLUForwardVecKernel(T *__restrict__ output,
                                       const T *__restrict__ input,
                                       int64_t rows, int64_t hidden) {
  const int64_t hidden_vecs = hidden / kVec;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row =
           static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < rows; row += row_step) {
    const T *gate_row = input + row * 2 * hidden;
    const T *up_row = gate_row + hidden;
    T *out_row = output + row * hidden;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < hidden_vecs; vc += col_step) {
      const int64_t col = vc * kVec;
      float gate[kVec];
      float up[kVec];
      LoadFloatVec<T, kVec>(gate_row + col, gate);
      LoadFloatVec<T, kVec>(up_row + col, up);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        gate[i] = up[i] * gate[i] * FastSigmoid(gate[i]);
      }
      StoreFloatVec<T, kVec>(out_row + col, gate);
    }
  }
}

template <typename T>
void LaunchSwiGLUForward(T *output, const T *input, int64_t rows,
                         int64_t hidden, cudaStream_t stream) {
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 8;
  if ((hidden % kVec) == 0 && IsAlignedTo(output, sizeof(T) * kVec) &&
      IsAlignedTo(input, sizeof(T) * kVec)) {
    const int64_t hidden_vecs = hidden / kVec;
    const dim3 block = Pick2DBlock(hidden_vecs);
    const dim3 grid = PickSwiGLUGrid(hidden_vecs, rows, block);
    SwiGLUForwardVecKernel<T, kVec>
        <<<grid, block, 0, stream>>>(output, input, rows, hidden);
    return;
  }
  const dim3 block = Pick2DBlock(hidden);
  const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(
                      CEIL_DIV(hidden, block.x), kMaxSwiGLUGrid)),
                  static_cast<unsigned int>(std::min<int64_t>(
                      CEIL_DIV(rows, block.y), kMaxSwiGLUGrid)));
  SwiGLUForwardKernel<T>
      <<<grid, block, 0, stream>>>(output, input, rows, hidden);
}

template <typename T, typename InputT, typename GradT>
__global__ void SwiGLUBackwardKernel(T *__restrict__ grad_input,
                                     const InputT *__restrict__ input,
                                     const GradT *__restrict__ grad_output,
                                     int64_t rows, int64_t hidden) {
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row =
           static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < rows; row += row_step) {
    const InputT *gate_row = input + row * 2 * hidden;
    const InputT *up_row = gate_row + hidden;
    const GradT *go_row = grad_output + row * hidden;
    T *gg_row = grad_input + row * 2 * hidden;
    T *gu_row = gg_row + hidden;
    for (int64_t col =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < hidden; col += col_step) {
      const float gate = Cast<float>(gate_row[col]);
      const float up = Cast<float>(up_row[col]);
      const float grad = Cast<float>(go_row[col]);
      const float sigmoid = FastSigmoid(gate);
      gg_row[col] =
          Cast<T>(grad * up * sigmoid * (1.0f + gate * (1.0f - sigmoid)));
      gu_row[col] = Cast<T>(grad * gate * sigmoid);
    }
  }
}

template <typename T, typename InputT, typename GradT, int kVec>
__global__ void SwiGLUBackwardVecKernel(T *__restrict__ grad_input,
                                        const InputT *__restrict__ input,
                                        const GradT *__restrict__ grad_output,
                                        int64_t rows, int64_t hidden) {
  const int64_t hidden_vecs = hidden / kVec;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row =
           static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < rows; row += row_step) {
    const InputT *gate_row = input + row * 2 * hidden;
    const InputT *up_row = gate_row + hidden;
    const GradT *go_row = grad_output + row * hidden;
    T *gg_row = grad_input + row * 2 * hidden;
    T *gu_row = gg_row + hidden;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < hidden_vecs; vc += col_step) {
      const int64_t col = vc * kVec;
      float gate[kVec];
      float up[kVec];
      float grad[kVec];
      LoadFloatVec<InputT, kVec>(gate_row + col, gate);
      LoadFloatVec<InputT, kVec>(up_row + col, up);
      LoadFloatVec<GradT, kVec>(go_row + col, grad);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float g = gate[i];
        const float u = up[i];
        const float go = grad[i];
        const float sigmoid = FastSigmoid(g);
        gate[i] = go * u * sigmoid * (1.0f + g * (1.0f - sigmoid));
        up[i] = go * g * sigmoid;
      }
      StoreFloatVec<T, kVec>(gg_row + col, gate);
      StoreFloatVec<T, kVec>(gu_row + col, up);
    }
  }
}

template <typename T, typename InputT, typename GradT>
void LaunchSwiGLUBackward(T *grad_input, const InputT *input,
                          const GradT *grad_output, int64_t rows,
                          int64_t hidden, cudaStream_t stream) {
  // Use kVec=4 whenever any operand is FP32 to avoid split 2x128-bit
  // loads/stores and register pressure; keep kVec=8 when all operands are
  // 16-bit.
  constexpr int kVec =
      (sizeof(T) == 2 && sizeof(InputT) == 2 && sizeof(GradT) == 2) ? 8 : 4;
  if ((hidden % kVec) == 0 && IsAlignedTo(grad_input, sizeof(T) * kVec) &&
      IsAlignedTo(input, sizeof(InputT) * kVec) &&
      IsAlignedTo(grad_output, sizeof(GradT) * kVec)) {
    const int64_t hidden_vecs = hidden / kVec;
    const dim3 block = Pick2DBlock(hidden_vecs);
    const dim3 grid = PickSwiGLUGrid(hidden_vecs, rows, block);
    SwiGLUBackwardVecKernel<T, InputT, GradT, kVec><<<grid, block, 0, stream>>>(
        grad_input, input, grad_output, rows, hidden);
    return;
  }
  const dim3 block = Pick2DBlock(hidden);
  const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(
                      CEIL_DIV(hidden, block.x), kMaxSwiGLUGrid)),
                  static_cast<unsigned int>(std::min<int64_t>(
                      CEIL_DIV(rows, block.y), kMaxSwiGLUGrid)));
  SwiGLUBackwardKernel<T, InputT, GradT><<<grid, block, 0, stream>>>(
      grad_input, input, grad_output, rows, hidden);
}

}  // namespace

std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->IsContiguous());
  auto output_dims = input->Dims();
  CHECK_GT(output_dims.size(), 0);
  CHECK_EQ(output_dims.back() % 2, 0);
  const int64_t hidden = output_dims.back() / 2;
  CHECK_GT(hidden, 0);
  output_dims.back() = hidden;

  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }
  const int64_t rows = static_cast<int64_t>(num_elements) / hidden;
  auto device = output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      LaunchSwiGLUForward(static_cast<float *>(output->DataPtr()),
                          static_cast<const float *>(input->DataPtr()), rows,
                          hidden, stream);
      break;
    case DataType::kBFLOAT16:
      LaunchSwiGLUForward(static_cast<nv_bfloat16 *>(output->DataPtr()),
                          static_cast<const nv_bfloat16 *>(input->DataPtr()),
                          rows, hidden, stream);
      break;
    default:
      LOG_LOC(FATAL, "CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

std::shared_ptr<Tensor> SwiGLUBackwardWithDtype(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, DataType output_dtype) {
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  CHECK_GT(input->Dims().size(), 0);
  const int64_t hidden = input->Dims().back() / 2;
  CHECK_GT(hidden, 0);
  CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());

  const DataType in_dtype = input->Dtype();
  const DataType go_dtype = grad_output->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), output_dtype, input->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }
  const int64_t rows = static_cast<int64_t>(num_elements) / hidden;
  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  auto dispatch_inputs = [&]<typename OutT>() -> bool {
    auto *out_ptr = static_cast<OutT *>(grad_input->DataPtr());
    if (in_dtype == DataType::kFLOAT32 && go_dtype == DataType::kFLOAT32) {
      LaunchSwiGLUBackward(out_ptr,
                           static_cast<const float *>(input->DataPtr()),
                           static_cast<const float *>(grad_output->DataPtr()),
                           rows, hidden, stream);
      return true;
    }
    if (in_dtype == DataType::kBFLOAT16 && go_dtype == DataType::kBFLOAT16) {
      LaunchSwiGLUBackward(
          out_ptr, static_cast<const nv_bfloat16 *>(input->DataPtr()),
          static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), rows,
          hidden, stream);
      return true;
    }
    if (in_dtype == DataType::kBFLOAT16 && go_dtype == DataType::kFLOAT32) {
      LaunchSwiGLUBackward(out_ptr,
                           static_cast<const nv_bfloat16 *>(input->DataPtr()),
                           static_cast<const float *>(grad_output->DataPtr()),
                           rows, hidden, stream);
      return true;
    }
    if (in_dtype == DataType::kFLOAT32 && go_dtype == DataType::kBFLOAT16) {
      LaunchSwiGLUBackward(
          out_ptr, static_cast<const float *>(input->DataPtr()),
          static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), rows,
          hidden, stream);
      return true;
    }
    return false;
  };

  bool handled = false;
  if (output_dtype == DataType::kFLOAT32) {
    handled = dispatch_inputs.template operator()<float>();
  } else if (output_dtype == DataType::kBFLOAT16) {
    handled = dispatch_inputs.template operator()<nv_bfloat16>();
  } else {
    const DataType default_dtype = PromoteDataTypes(in_dtype, go_dtype);
    if (default_dtype != output_dtype) {
      auto tmp = SwiGLUBackwardWithDtype(input, grad_output, default_dtype);
      return std::make_shared<Tensor>(tmp->To(output_dtype));
    }
  }
  if (!handled) {
    LOG_LOC(FATAL, "CUDA SwiGLUBackward: unsupported data type combination");
  }
  return grad_input;
}

std::shared_ptr<Tensor> SwiGLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  return SwiGLUBackwardWithDtype(
      input, grad_output,
      PromoteDataTypes(input->Dtype(), grad_output->Dtype()));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SWIGLU_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUForward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackwardWithDtype)

#undef REGISTER_CUDA_SWIGLU_KERNEL
