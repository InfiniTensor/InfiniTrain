#include <cstdint>
#include <limits>
#include <memory>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

// Logical shape [batch, time, head, channel]. Both Q/K slices and the
// transposed upstream gradient can have gaps between neighboring heads.
template <typename T>
__global__ void InterleavedRotaryKernel(const T *x, const float *freqs,
                                        float2 *out, int pairs, int row_pairs,
                                        int64_t s0, int64_t s1, int64_t s2,
                                        int64_t s3, bool backward) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= row_pairs) {
    return;
  }
  const int64_t b = blockIdx.z;
  const int64_t t = blockIdx.y;
  const int h = i / pairs;
  const int j = i % pairs;
  const int64_t offset = b * s0 + t * s1 + h * s2 + (2 * j) * s3;
  const float x0 = common::cuda::Cast<float>(x[offset]);
  const float x1 = common::cuda::Cast<float>(x[offset + s3]);
  const int64_t f = 2 * (t * pairs + j);
  const float c = freqs[f];
  const float s = freqs[f + 1];
  // Preserve separate FP32 rounding at the original Mul and Add/Sub nodes.
  // Backpropagation applies the transpose, not a division by c*c + s*s.
  const float y0 = backward ? __fadd_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))
                            : __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
  const float y1 = backward ? __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x0, s))
                            : __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
  out[(b * gridDim.y + t) * row_pairs + i] = make_float2(y0, y1);
}

std::shared_ptr<Tensor> InterleavedRotary(std::shared_ptr<Tensor> x,
                                          std::shared_ptr<Tensor> freqs,
                                          bool backward) {
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK(dims[0] > 0 && dims[0] <= 65535 && dims[1] > 0 && dims[1] <= 65535);
  CHECK(dims[3] > 0 && dims[3] % 2 == 0 && dims[2] > 0 &&
        dims[2] <= std::numeric_limits<int>::max() / dims[3]);
  const auto device = x->GetDevice();
  CHECK(freqs->GetDevice() == device && freqs->IsContiguous() &&
        freqs->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(freqs->NumElements(), dims[1] * dims[3]);
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int pairs = static_cast<int>(dims[3] / 2);
  const int row_pairs = static_cast<int>(dims[2] * pairs);
  constexpr int kThreads = 256;
  const dim3 grid((row_pairs + kThreads - 1) / kThreads, dims[1], dims[0]);
  const auto &s = x->Strides();
  const auto launch = [&](const auto *input) {
    InterleavedRotaryKernel<<<grid, kThreads, 0, stream>>>(
        input, static_cast<const float *>(freqs->DataPtr()),
        static_cast<float2 *>(output->DataPtr()), pairs, row_pairs, s[0], s[1],
        s[2], s[3], backward);
  };
  if (x->Dtype() == DataType::kBFLOAT16) {
    launch(static_cast<const nv_bfloat16 *>(x->DataPtr()));
  } else {
    CHECK(x->Dtype() == DataType::kFLOAT32);
    launch(static_cast<const float *>(x->DataPtr()));
  }
  CUDA_CHECK(cudaGetLastError());
  return output;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, InterleavedRotary,
                infini_train::kernels::cuda::InterleavedRotary)
