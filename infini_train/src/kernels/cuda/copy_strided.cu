#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
template <class T>
__global__ void CopyLayout(const T *src, T *dst, size_t n, StrideIndex a,
                           StrideIndex b) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[b.Offset(i)] = src[a.Offset(i)];
}

// Preserve coalesced loads/stores for contiguous rows in B,H,T,D layouts.
template <class T>
__global__ void CopyRows(const T *src, T *dst, int n, int width, int inner,
                         int middle, int s0, int s1, int s2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = i / width;
  dst[i] = src[(row / inner / middle) * s0 + ((row / inner) % middle) * s1 +
               (row % inner) * s2 + i % width];
}
void CopyStrided(const Tensor *src, Tensor *dst) {
  auto device = src->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  size_t n = src->NumElements();
  if (!n) return;
  auto a = IndexOf(*src), b = IndexOf(*dst);
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      src->Dtype(),
      [&]<class T>() {
        auto in = static_cast<const T *>(src->DataPtr());
        auto out = static_cast<T *>(dst->DataPtr());
        if (a.rank == 4 && !b.rank && a.strides[3] == 1 && n < INT32_MAX &&
            a.strides[0] < INT32_MAX / a.sizes[0] &&
            a.strides[1] < INT32_MAX / a.sizes[1] &&
            a.strides[2] < INT32_MAX / a.sizes[2] &&
            a.strides[0] * a.sizes[0] + a.strides[1] * a.sizes[1] +
                    a.strides[2] * a.sizes[2] + a.sizes[3] <
                INT32_MAX) {
          CopyRows<<<(n + 255) / 256, 256, 0, stream>>>(
              in, out, n, a.sizes[3], a.sizes[2], a.sizes[1], a.strides[0],
              a.strides[1], a.strides[2]);
        } else {
          CopyLayout<<<(n + 255) / 256, 256, 0, stream>>>(in, out, n, a, b);
        }
      },
      "CUDA CopyStrided");
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CopyStrided,
                infini_train::kernels::cuda::CopyStrided)
