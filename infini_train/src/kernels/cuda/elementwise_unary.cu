#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/elementwise_common.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;

template <typename T, typename Func>
__global__ void UnaryForwardKernel(T* output, Func fn, size_t num_elements,
                                   size_t offset, const T* input) {
  size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = fn(input[idx]);
  }
}

template <typename T, typename Func>
__global__ void UnaryStridedForward(
    T* output, const T* input, Func fn, size_t count,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    output[i] = fn(input[CudaOffset(i, layout.ndim, layout.out_strides,
                                    layout.in_strides)]);
}

// Backward kernel for unary operators
template <typename T, typename Func>
__global__ void UnaryBackwardKernel(T* output, Func fn, size_t num_elements,
                                    size_t offset, const T* grad_output,
                                    const T* input) {
  size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    if constexpr (std::is_same_v<T, half>) {
      const float g = common::cuda::Cast<float>(grad_output[idx]);
      const float x = input ? common::cuda::Cast<float>(input[idx]) : 0.0f;
      output[idx] = common::cuda::Cast<half>(g * fn(x));
    } else {
      output[idx] = Mul<T>(grad_output[idx], fn(input ? input[idx] : T(0)));
    }
  }
}

template <typename T, typename Func>
__global__ void UnaryStridedBackward(
    T* output, const T* grad, const T* input, Func fn, size_t count,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout layout) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int64_t g, x;
    CudaOffsets2(i, layout.ndim, layout.out_strides, layout.a_strides,
                 layout.b_strides, g, x);
    if constexpr (std::is_same_v<T, half>) {
      const float dy = common::cuda::Cast<float>(grad[g]);
      const float value = input ? common::cuda::Cast<float>(input[x]) : 0.0f;
      output[i] = common::cuda::Cast<half>(dy * fn(value));
    } else {
      output[i] = Mul(grad[g], fn(input ? input[x] : T(0)));
    }
  }
}

template <typename T, typename Func>
void LaunchUnaryForward(Func func, Tensor& output, const Tensor& input) {
  const size_t count = output.NumElements();
  if (!count) return;
  const auto stream = GetCudaStream(output.GetDevice());
  auto* out = static_cast<T*>(output.DataPtr());
  const auto* in = static_cast<const T*>(input.DataPtr());

  if (!input.IsContiguous()) {
    const auto layout = MakeCudaUnaryLayout(input.Dims(), input.Strides());
    UnaryStridedForward<<<ElementwiseBlocks(count), 256, 0, stream>>>(
        out, in, func, count, layout);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  LaunchElementwiseGrid(count, [&](dim3 grid, dim3 block, size_t offset) {
    UnaryForwardKernel<<<grid, block, 0, stream>>>(out, func, count, offset,
                                                   in);
    CUDA_CHECK(cudaGetLastError());
  });
}

template <typename T, typename Func>
void LaunchUnaryBackward(Func func, Tensor& output, const Tensor& grad_output,
                         const Tensor* input) {
  const size_t count = output.NumElements();
  if (!count) return;
  const auto stream = GetCudaStream(output.GetDevice());
  auto* out = static_cast<T*>(output.DataPtr());
  const auto* grad = static_cast<const T*>(grad_output.DataPtr());
  const auto* in = input ? static_cast<const T*>(input->DataPtr()) : nullptr;

  if (!grad_output.IsContiguous() || (input && !input->IsContiguous())) {
    const auto layout =
        MakeCudaBinaryLayout(output.Dims(), grad_output.Strides(),
                             input ? input->Strides() : grad_output.Strides());
    UnaryStridedBackward<<<ElementwiseBlocks(count), 256, 0, stream>>>(
        out, grad, in, func, count, layout);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  LaunchElementwiseGrid(count, [&](dim3 grid, dim3 block, size_t offset) {
    UnaryBackwardKernel<<<grid, block, 0, stream>>>(out, func, count, offset,
                                                    grad, in);
    CUDA_CHECK(cudaGetLastError());
  });
}

template <typename Func>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor>& input,
                                     Func unary_fn) {
  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());

  switch (dtype) {
    case DataType::kFLOAT32:
      LaunchUnaryForward<float>(unary_fn, *output, *input);
      break;
    case DataType::kBFLOAT16:
      LaunchUnaryForward<nv_bfloat16>(unary_fn, *output, *input);
      break;
    case DataType::kFLOAT16:
      LaunchUnaryForward<half>(
          [unary_fn] __device__(half x) {
            return common::cuda::Cast<half>(
                unary_fn(common::cuda::Cast<float>(x)));
          },
          *output, *input);
      break;
    case DataType::kINT64:
      LaunchUnaryForward<int64_t>(unary_fn, *output, *input);
      break;
    default:
      LOG_LOC(FATAL, "CUDA unary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& a, Func unary_fn) {
  auto dtype = grad_output->Dtype();
  auto a_dtype = a ? a->Dtype() : dtype;
  DataType promoted_type = PromoteDataTypes(dtype, a_dtype);

  auto grad_output_promoted =
      dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto output = std::make_shared<Tensor>(grad_output->Dims(), promoted_type,
                                         grad_output->GetDevice());

  switch (promoted_type) {
    case DataType::kFLOAT32:
      LaunchUnaryBackward<float>(unary_fn, *output, *grad_output_promoted,
                                 a_promoted.get());
      break;
    case DataType::kBFLOAT16:
      LaunchUnaryBackward<nv_bfloat16>(unary_fn, *output, *grad_output_promoted,
                                       a_promoted.get());
      break;
    case DataType::kFLOAT16:
      LaunchUnaryBackward<half>(unary_fn, *output, *grad_output_promoted,
                                a_promoted.get());
      break;
    case DataType::kINT64:
      LaunchUnaryBackward<int64_t>(unary_fn, *output, *grad_output_promoted,
                                   a_promoted.get());
      break;
    default:
      LOG_LOC(FATAL, "CUDA unary backward: 'Unsupported data type'");
  }

  return output;
}

}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Neg(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor>& grad_output) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, nullptr,
                                                      [] __device__(auto x) {
                                                        return decltype(x){-1};
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input,
                               [] __device__(auto x) { return Reciprocal(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Div(decltype(x){-1}, Mul(x, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Sin(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor>& grad_output,
                                    const std::shared_ptr<Tensor>& input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor>& grad_output,
                                    const std::shared_ptr<Tensor>& input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Neg(Sin(x)); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Tanh(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor>& grad_output,
                                     const std::shared_ptr<Tensor>& output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, output,
               [] __device__(auto x) { return decltype(x){1} - Mul(x, x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor>& input,
                                   float scalar, bool scalar_is_base) {
  DISPATCH(input->Dtype(), WRAP({
             if (scalar_is_base) {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(static_cast<decltype(x)>(scalar), x);
               });
             } else {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 // BF16 squares can be exact midpoints. A log/exp
                 // approximation loses the tie before rounding to BF16.
                 if (scalar == 2.0f) return Mul(x, x);
                 return Pow(x, static_cast<decltype(x)>(scalar));
               });
             }
           }),
           INFINI_ALL_FLOATING_TYPES);
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor>& grad_output,
                                    const std::shared_ptr<Tensor>& input,
                                    float scalar, bool scalar_is_base) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, input,
               [scalar, scalar_is_base] __device__(auto x) {
                 if (!scalar_is_base && scalar == 0.0f) return decltype(x){0};
                 auto casted_scalar = common::cuda::Cast<decltype(x)>(scalar);
                 if (scalar_is_base) {
                   return Mul(Log(casted_scalar), Pow(casted_scalar, x));
                 } else {
                   if (scalar == 2.0f) return Mul(casted_scalar, x);
                   return Mul(casted_scalar,
                              Pow(x, casted_scalar - decltype(x){1}));
                 }
               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Rsqrt(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor>& grad_output,
    const std::shared_ptr<Tensor>& input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Mul(static_cast<decltype(x)>(-0.5),
                                             Mul(Reciprocal(x), Rsqrt(x)));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Exp(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor>& grad_output,
                                    const std::shared_ptr<Tensor>& output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto y) { return y; });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Log(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor>& grad_output,
                                    const std::shared_ptr<Tensor>& input) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, input,
                                                      [] __device__(auto x) {
                                                        return Reciprocal(x);
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor>& a,
                                            float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return x == static_cast<decltype(x)>(scalar)
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor>& a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x < static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor>& a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x <= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor>& a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x > static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor>& a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x >= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor>& a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Add(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor>& grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [] __device__(auto x) {
                                  return common::cuda::Cast<decltype(x)>(1);
                                });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor>& a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             using T = decltype(x);
                             if constexpr (std::is_same_v<T, nv_bfloat16> ||
                                           std::is_same_v<T, half>)
                               return Cast<T>(Cast<float>(x) * scalar);
                             return Mul(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor>& grad_output, float scalar) {
  return MulScalarForward(grad_output, scalar);
}

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor>& input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Sigmoid(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidBackward(
    const std::shared_ptr<Tensor>& output,
    const std::shared_ptr<Tensor>& grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto x) {
                                  return Mul(x, Sub(decltype(x){1}, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ELEMENTWISE_KERNEL(kernel_name)       \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, true, false)

REGISTER_CUDA_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidBackward)

#undef REGISTER_CUDA_ELEMENTWISE_KERNEL
