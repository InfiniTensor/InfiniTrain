#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
template <typename T, typename O>
__global__ void RotatePairs(const T* input, const float* freq, O* output,
                            StridedLayout layout, size_t pairs, bool inverse) {
  const size_t pair =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair >= pairs) return;
  const int64_t half = layout.sizes[3] / 2;
  const auto feature = pair % half;
  const auto row = pair / half;
  const auto head = row % layout.sizes[2];
  const auto token = (row / layout.sizes[2]) % layout.sizes[1];
  const auto batch = row / layout.sizes[2] / layout.sizes[1];
  const auto offset = batch * layout.strides[0] + token * layout.strides[1] +
                      head * layout.strides[2] +
                      2 * feature * layout.strides[3];
  const float a = common::cuda::Cast<float>(input[offset]);
  const float b = common::cuda::Cast<float>(input[offset + layout.strides[3]]);
  const float c = freq[2 * (token * half + feature)];
  const float s = freq[2 * (token * half + feature) + 1];
  // Match the two separately rounded products in the composite autograd path.
  const float angle = inverse ? -s : s;
  output[2 * pair] = __fmul_rn(a, c) - __fmul_rn(b, angle);
  output[2 * pair + 1] = __fmul_rn(a, angle) + __fmul_rn(b, c);
}
}  // namespace

template <typename O>
std::shared_ptr<Tensor> RotateImpl(const std::shared_ptr<Tensor>& input,
                                   const std::shared_ptr<Tensor>& freq,
                                   bool inverse) {
  const auto device = input->GetDevice();
  auto result = std::make_shared<Tensor>(
      input->Dims(), sizeof(O) == 4 ? DataType::kFLOAT32 : DataType::kBFLOAT16,
      device);
  const auto stream =
      static_cast<core::cuda::CudaStream*>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const auto pairs = input->NumElements() / 2;
  const auto layout = StridedLayout::From(*input);
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      input->Dtype(),
      [&]<typename T>() {
        RotatePairs<<<(pairs + 255) / 256, 256, 0, stream>>>(
            static_cast<const T*>(input->DataPtr()),
            static_cast<const float*>(freq->DataPtr()),
            static_cast<O*>(result->DataPtr()), layout, pairs, inverse);
      },
      "Interleaved rotary");
  CUDA_CHECK(cudaGetLastError());
  return result;
}
std::shared_ptr<Tensor> InterleavedRotary(const std::shared_ptr<Tensor>& input,
                                          const std::shared_ptr<Tensor>& freq,
                                          bool inverse) {
  return RotateImpl<float>(input, freq, inverse);
}
std::shared_ptr<Tensor> RotaryForMatmul(const std::shared_ptr<Tensor>& input,
                                        const std::shared_ptr<Tensor>& freq) {
  return RotateImpl<nv_bfloat16>(input, freq, false);
}
namespace {
using BF = nv_bfloat16;
using Ptr = std::shared_ptr<Tensor>;
using List = std::vector<Ptr>;

// One warp handles one head at one token. Each row contains 4G Q, G K,
// G V heads. Consecutive lanes operate on complex pairs.
__global__ void RotatePacked(const BF* x, const float* f, BF* out, int groups,
                             int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int row = (i / 32) / (6 * groups);
  const int head = i / 32 - row * 6 * groups;
  const int pos = (row % 64) * 64 + 2 * (i % 32);
  const float a = x[2 * i], b = x[2 * i + 1];
  if (head < 5 * groups) {
    const float c = f[pos], s = f[pos + 1];
    out[2 * i] = BF(__fmul_rn(a, c) - __fmul_rn(b, s));
    out[2 * i + 1] = BF(__fmul_rn(a, s) + __fmul_rn(b, c));
  } else {
    out[2 * i] = x[2 * i];
    out[2 * i + 1] = x[2 * i + 1];
  }
}

// dK and dV have a real repeat dimension. Reduce in increasing repeat
// order before the inverse rotation, then write each disjoint slice once.
template <typename O>
__global__ void ReduceRotatePacked(const float* q, const float* k,
                                   const float* v, const float* f, O* out,
                                   int groups, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int row = (i / 32) / (6 * groups);
  const int head = i / 32 - row * 6 * groups;
  const int pos = (row % 64) * 64 + 2 * (i % 32);
  const int batch = (row / 64) * 4 * groups;
  float a, b;
  if (head < 4 * groups) {
    const int j = (batch + head) * 4096 + pos;
    a = q[j];
    b = q[j + 1];
  } else {
    const float* data = head < 5 * groups ? k : v;
    const int j = (batch + (head % groups) * 4) * 4096 + pos;
    a = 0;
    b = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      a = __fadd_rn(a, data[j + r * 4096]);
      b = __fadd_rn(b, data[j + r * 4096 + 1]);
    }
  }
  if (head < 5 * groups) {
    const float c = f[pos], s = -f[pos + 1];
    out[2 * i] = O(__fmul_rn(a, c) - __fmul_rn(b, s));
    out[2 * i + 1] = O(__fmul_rn(a, s) + __fmul_rn(b, c));
  } else {
    out[2 * i] = O(a);
    out[2 * i + 1] = O(b);
  }
}
}  // namespace
List GroupedRotaryForward(const Ptr& x, const Ptr& freq) {
  const auto device = x->GetDevice();
  auto stream = static_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const auto& dims = x->Dims();
  auto storage = std::make_shared<Tensor>(dims, DataType::kBFLOAT16, device);
  const int n = x->NumElements() / 2;
  const int64_t width = dims[2], groups = width / 384;
  RotatePacked<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const BF*>(x->DataPtr()),
      static_cast<const float*>(freq->DataPtr()),
      static_cast<BF*>(storage->DataPtr()), groups, n);
  CUDA_CHECK(cudaGetLastError());
  const std::vector<int64_t> shape{dims[0], groups, 4, 64, 64};
  auto heads = [&](int offset) {
    const std::vector<int64_t> strides{64 * width, offset ? 64 : 256,
                                       offset ? 0 : 64, width, 1};
    return std::make_shared<Tensor>(*storage, offset * groups * 64 * sizeof(BF),
                                    shape, strides);
  };
  return {heads(0), heads(4), heads(5)};
}
Ptr GroupedRotaryBackward(const List& g, const Ptr& freq, bool direct) {
  const auto device = g[0]->GetDevice();
  const auto& shape = g[0]->Dims();
  for (const auto& x : g)
    CHECK(x->IsContiguous() && x->Dtype() == DataType::kFLOAT32 &&
          x->Dims() == shape);
  auto stream = static_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const std::vector<int64_t> dims{shape[0], 64, shape[1] * 384};
  auto out = std::make_shared<Tensor>(
      dims, direct ? DataType::kBFLOAT16 : DataType::kFLOAT32, device);
  const int n = out->NumElements() / 2;
  VLOG(2) << "layout_write stage=rope op=ReduceRotatePacked bytes="
          << out->SizeInBytes();
  auto launch = [&]<typename O>() {
    ReduceRotatePacked<<<(n + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(g[0]->DataPtr()),
        static_cast<const float*>(g[1]->DataPtr()),
        static_cast<const float*>(g[2]->DataPtr()),
        static_cast<const float*>(freq->DataPtr()),
        static_cast<O*>(out->DataPtr()), shape[1], n);
  };
  if (direct)
    launch.template operator()<BF>();
  else
    launch.template operator()<float>();
  CUDA_CHECK(cudaGetLastError());
  return out;
}
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryForMatmul,
                infini_train::kernels::cuda::RotaryForMatmul)

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, InterleavedRotary,
                infini_train::kernels::cuda::InterleavedRotary)

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, GroupedRotaryForward,
                infini_train::kernels::cuda::GroupedRotaryForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, GroupedRotaryBackward,
                infini_train::kernels::cuda::GroupedRotaryBackward)
