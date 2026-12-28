#include <algorithm>
#include <cstddef>
#include <memory>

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

// Pass the exponent exactly as in PowForward and PowBackward. Keeping it
// dynamic avoids replacing powf by differently rounded multiplies. Explicit
// rounding preserves the boundaries between kernels of the original graph.
template <typename T, bool Backward>
__global__ void NewGELUKernel(float *out, const T *input, const float *dy,
                              size_t count, float exponent) {
  constexpr float kC = 0.7978845608028654f;  // sqrt(2/pi)
  constexpr float kA = 0.044715f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const float x = Cast<float>(input[i]);
    // The left branch multiplies in the input type even under autocast.
    const float half_x = Cast<float>(Mul(input[i], T(0.5f)));
    const float cube = powf(x, exponent);
    const float u = __fadd_rn(x, __fmul_rn(kA, cube));
    const float t = tanhf(__fmul_rn(kC, u));
    const float scale = __fadd_rn(1.f, t);
    if constexpr (Backward) {
      // Recreate the saved values from x, and accumulate the three paths
      // in the same order as the depth-first autograd traversal.
      const float grad = dy[i];
      const float left = __fmul_rn(__fmul_rn(grad, scale), 0.5f);
      const float dt = __fmul_rn(grad, half_x);
      const float du = __fmul_rn(__fmul_rn(dt, 1.f - t * t), kC);
      const float d_pow = __fmul_rn(exponent, powf(x, exponent - 1.f));
      const float right = __fmul_rn(__fmul_rn(du, kA), d_pow);
      out[i] = __fadd_rn(__fadd_rn(left, du), right);
    } else {
      out[i] = __fmul_rn(half_x, scale);
    }
  }
}

template <bool Backward>
std::shared_ptr<Tensor> LaunchNewGELU(const std::shared_ptr<Tensor> &x,
                                      const std::shared_ptr<Tensor> &dy) {
  CHECK(x->IsContiguous());
  CHECK(x->Dtype() == DataType::kFLOAT32 || x->Dtype() == DataType::kBFLOAT16);
  const auto device = x->GetDevice();
  const size_t n = x->NumElements();
  const float *grad = nullptr;
  if constexpr (Backward) {
    CHECK(dy && dy->IsContiguous() && dy->Dtype() == DataType::kFLOAT32);
    CHECK(dy->Dims() == x->Dims() && dy->GetDevice() == device);
    grad = static_cast<const float *>(dy->DataPtr());
  }
  auto out = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, device);
  if (n == 0) {
    return out;
  }
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const dim3 block(ChooseBlockSize(n));
  const dim3 grid(std::min(CEIL_DIV(n, block.x), static_cast<size_t>(65535)));
  auto *dst = static_cast<float *>(out->DataPtr());
  if (x->Dtype() == DataType::kFLOAT32) {
    NewGELUKernel<float, Backward><<<grid, block, 0, stream>>>(
        dst, static_cast<const float *>(x->DataPtr()), grad, n, 3.f);
  } else {
    NewGELUKernel<nv_bfloat16, Backward><<<grid, block, 0, stream>>>(
        dst, static_cast<const nv_bfloat16 *>(x->DataPtr()), grad, n, 3.f);
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}
}  // namespace

std::shared_ptr<Tensor> NewGELUForward(const std::shared_ptr<Tensor> &x) {
  return LaunchNewGELU<false>(x, nullptr);
}

std::shared_ptr<Tensor> NewGELUBackward(const std::shared_ptr<Tensor> &x,
                                        const std::shared_ptr<Tensor> &dy) {
  return LaunchNewGELU<true>(x, dy);
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, NewGELUForward,
                infini_train::kernels::cuda::NewGELUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, NewGELUBackward,
                infini_train::kernels::cuda::NewGELUBackward)
