#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T, bool backward, bool strided, typename Layout>
__global__ void GatherKernel(const T *src, const int64_t *index, T *out,
                             const INFINITRAIN_GRID_CONSTANT Layout layout,
                             int64_t extent, int64_t gather_stride,
                             int64_t total) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    int64_t base, idx = i, grad = i;
    if constexpr (strided) {
      if constexpr (backward) {
        CudaOffsets3(i, layout.ndim, layout.out_strides, layout.a_strides,
                     layout.b_strides, layout.c_strides, base, idx, grad);
      } else {
        CudaOffsets2(i, layout.ndim, layout.out_strides, layout.a_strides,
                     layout.b_strides, base, idx);
      }
    } else {
      base = CudaOffset(i, layout.ndim, layout.out_strides, layout.in_strides);
    }
    auto j = index[idx];
    if (j < 0) j += extent;
    if (j < 0) j = 0;
    if (j >= extent) j = extent - 1;
    const auto pos = base + j * gather_stride;
    if constexpr (backward)
      atomicAdd(out + pos, src[grad]);
    else
      out[i] = src[pos];
  }
}

template <bool backward>
std::shared_ptr<Tensor> Gather(const Tensor &src, const Tensor &index,
                               int64_t dim,
                               const std::vector<int64_t> &in_dims) {
  const auto &idx_dims = index.Dims();
  CHECK_EQ(in_dims.size(), idx_dims.size());
  CHECK(src.GetDevice() == index.GetDevice());
  CHECK(index.Dtype() == DataType::kINT64);
  dim = layout::NormalizeDim(dim, in_dims.size());
  for (size_t d = 0; d < in_dims.size(); ++d) {
    if (d != static_cast<size_t>(dim)) CHECK_LE(idx_dims[d], in_dims[d]);
  }
  if constexpr (backward) CHECK(src.Dims() == idx_dims);
  const auto device = src.GetDevice();
  auto result = std::make_shared<Tensor>(backward ? in_dims : idx_dims,
                                         src.Dtype(), device);
  if (!result->NumElements()) return result;
  if constexpr (backward) result->Fill(0.f);
  const int64_t total = index.NumElements();
  if (!total) return result;
  const auto extent = in_dims[dim];
  CHECK_GT(extent, 0);

  // The indirect coordinate is added after decoding all other coordinates.
  auto base_strides = backward ? result->Strides() : src.Strides();
  const auto gather_stride = base_strides[dim];
  base_strides[dim] = 0;
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  const int blocks = std::min<int64_t>(1 + (total - 1) / kThreads, 65535);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      src.Dtype(),
      [&]<typename T>() {
        auto launch = [&]<bool strided, typename Layout>(const Layout &layout) {
          GatherKernel<T, backward, strided><<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(src.DataPtr()),
              static_cast<const int64_t *>(index.DataPtr()),
              static_cast<T *>(result->DataPtr()), layout, extent,
              gather_stride, total);
          CUDA_CHECK(cudaGetLastError());
        };
        if (src.IsContiguous() && index.IsContiguous()) {
          launch.template operator()<false>(
              MakeCudaUnaryLayout(idx_dims, base_strides));
        } else if constexpr (backward) {
          launch.template operator()<true>(MakeCudaTernaryLayout(
              idx_dims, base_strides, index.Strides(), src.Strides()));
        } else {
          launch.template operator()<true>(
              MakeCudaBinaryLayout(idx_dims, base_strides, index.Strides()));
        }
      },
      "CUDA Gather");
  return result;
}

}  // namespace

std::shared_ptr<Tensor> GatherForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &index,
                                      int64_t dim) {
  return Gather<false>(*input, *index, dim, input->Dims());
}

std::shared_ptr<Tensor> GatherBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &index, int64_t dim,
    const std::vector<int64_t> &input_dims) {
  return Gather<true>(*grad_output, *index, dim, input_dims);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_GATHER_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, true, false)

REGISTER_CUDA_GATHER_KERNEL(GatherForward)
REGISTER_CUDA_GATHER_KERNEL(GatherBackward)

#undef REGISTER_CUDA_GATHER_KERNEL
