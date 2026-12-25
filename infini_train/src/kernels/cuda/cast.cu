#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kMaxCastDims = 8;

// POD metadata for casting a strided input. Passed by value so it lives in CUDA
// kernel parameter memory.
struct CastMeta {
  int ndim;
  int64_t dims[kMaxCastDims];
  int64_t strides[kMaxCastDims];
  int64_t out_strides[kMaxCastDims];
};

inline CastMeta MakeCastMeta(const Tensor &input) {
  const auto &dims = input.Dims();
  const auto &strides = input.Strides();
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxCastDims)
      << "Cast ndim exceeds kMaxCastDims (" << kMaxCastDims << ")";
  CastMeta m{};
  m.ndim = ndim;
  const auto out_strides = ComputeStrides(dims);
  for (int i = 0; i < ndim; ++i) {
    m.dims[i] = dims[i];
    m.strides[i] = strides[i];
    m.out_strides[i] = out_strides[i];
  }
  return m;
}
}  // namespace

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

// Strided cast: reads `src` through its layout metadata.
template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *dst, const Tsrc *src, CastMeta meta,
                                  size_t num_elements, size_t offset) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
  if (idx < num_elements) {
    int64_t src_offset = 0;
    for (int i = 0; i < meta.ndim; ++i) {
      const int64_t coord =
          (static_cast<int64_t>(idx) / meta.out_strides[i]) % meta.dims[i];
      src_offset += coord * meta.strides[i];
    }
    dst[idx] = common::cuda::Cast<Tdst>(src[src_offset]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t num_elements = input->NumElements();
  dim3 block_dims(256);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;
  const bool strided = !input->IsContiguous();
  const CastMeta meta = strided ? MakeCastMeta(*input) : CastMeta{};

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        for (size_t offset = 0; offset < num_elements; offset += step) {
          if (strided) {
            CastStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, meta, num_elements, offset);
          } else {
            CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, num_elements, offset);
          }
        }
      },
      "CUDA Cast");

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
