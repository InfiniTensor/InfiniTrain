#include <algorithm>
#include <array>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

namespace infini_train::kernels::cuda {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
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
  const size_t step = static_cast<size_t>(grid_dims.x) * block_dims.x;

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        for (size_t offset = 0; offset < num_elements; offset += step) {
          CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
              dst, src, num_elements, offset);
        }
      },
      "CUDA Cast");

  return {dst_tensor};
}
template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *dst, const Tsrc *src, size_t count,
                                  StridedIterator<1> src_layout) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = common::cuda::Cast<Tdst>(src[src_layout.Offset(i)]);
  }
}

std::shared_ptr<Tensor> CastStrided(std::shared_ptr<Tensor> input,
                                    DataType dtype) {
  StridedIterator<1> input_layout;
  if (!input_layout.Init(*input, {input.get()})) return nullptr;
  if (!input->IsContiguous() && input->NumElements() > 0) {
    auto sizes = input->Dims();
    bool expanded = false;
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (sizes[i] > 1 && input->Strides()[i] == 0) {
        sizes[i] = 1;
        expanded = true;
      }
    }
    if (expanded) {
      auto physical =
          std::make_shared<Tensor>(*input, 0, sizes, input->Strides());
      auto converted = physical->IsContiguous() ? Cast(physical, dtype)
                                                : CastStrided(physical, dtype);
      if (!converted) return nullptr;
      auto strides = converted->Strides();
      for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] != input->Dims()[i]) strides[i] = 0;
      }
      return std::make_shared<Tensor>(*converted, 0, input->Dims(), strides);
    }
  }
  if (input->NumElements() > 0 && input->IsNonOverlappingAndDense()) {
    auto physical = Cast(input, dtype);
    return std::make_shared<Tensor>(*physical, 0, input->Dims(),
                                    input->Strides());
  }
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const auto count = input->NumElements();
  if (count == 0) return output;

  const auto device = input->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  VLOG(2) << "CastStrided rank=" << input_layout.rank
          << " index_bits=" << (input_layout.narrow ? 32 : 64)
          << " read_bytes=" << input->SizeInBytes()
          << " write_bytes=" << output->SizeInBytes();
  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        CastStridedKernel<<<CEIL_DIV(count, 256), 256, 0, stream>>>(
            static_cast<Tdst *>(output->DataPtr()),
            static_cast<const Tsrc *>(input->DataPtr()), count, input_layout);
      },
      "CUDA CastStrided");
  return output;
}

template <typename T>
__global__ void CopyStridedKernel(T *dst, const T *src, size_t count,
                                  StridedIterator<2> layout) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto offset = layout.At(i);
    dst[offset.data[0]] = src[offset.data[1]];
  }
}

bool CopyStrided(Tensor *dst, const Tensor *src) {
  StridedIterator<2> layout;
  if (!layout.Init(*src, {dst, src})) return false;
  const auto device = src->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const auto count = src->NumElements();
  const size_t lanes = sizeof(uint4) / kDataTypeToSize.at(src->Dtype());
  const bool vectorized =
      !(reinterpret_cast<uintptr_t>(dst->DataPtr()) % alignof(uint4)) &&
      !(reinterpret_cast<uintptr_t>(src->DataPtr()) % alignof(uint4)) &&
      layout.Vectorize(lanes);
  VLOG(2) << "CopyFrom path=cuda_strided rank=" << layout.rank
          << " index_bits=" << (layout.narrow ? 32 : 64)
          << " lanes=" << (vectorized ? lanes : 1)
          << " bytes=" << src->SizeInBytes();
  if (vectorized) {
    CopyStridedKernel<<<CEIL_DIV(count / lanes, 256), 256, 0, stream>>>(
        static_cast<uint4 *>(dst->DataPtr()),
        static_cast<const uint4 *>(src->DataPtr()), count / lanes, layout);
    return true;
  }
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      src->Dtype(),
      [=]<typename T>() {
        CopyStridedKernel<<<CEIL_DIV(count, 256), 256, 0, stream>>>(
            static_cast<T *>(dst->DataPtr()),
            static_cast<const T *>(src->DataPtr()), count, layout);
      },
      "CUDA CopyStrided");
  return true;
}

// Tensor::CopyFrom has already validated equal dtype, shape and a unique
// destination. All CUDA work uses the caller's current stream for this device.
void CopyHostDeviceStrided(Tensor *dst, const Tensor *src) {
  const bool h2d = src->GetDevice().IsCPU();
  const auto device = h2d ? dst->GetDevice() : src->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const auto kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
  const auto bytes = src->SizeInBytes();
  const auto src_stride = src->MatrixRowStride();
  const auto dst_stride = dst->MatrixRowStride();
  if (src_stride > 0 && dst_stride > 0) {
    const size_t elem = kDataTypeToSize.at(src->Dtype());
    const size_t width = src->Dims().back() * elem;
    const size_t height = bytes / width;
    int pitch_limit = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&pitch_limit, cudaDevAttrMaxPitch,
                                      device.index()));
    if (std::max(src_stride, dst_stride) <=
            static_cast<int64_t>(pitch_limit / elem) &&
        (width >= 256 || height <= 32)) {
      VLOG(2) << "CopyFrom path=cuda_2d direction=" << (h2d ? "H2D" : "D2H")
              << " rows=" << height << " block_bytes=" << width
              << " bytes=" << bytes;
      dst->MarkModified();
      CUDA_CHECK(cudaMemcpy2DAsync(dst->DataPtr(), dst_stride * elem,
                                   src->DataPtr(), src_stride * elem, width,
                                   height, kind, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return;
    }
  }

  // Gather/scatter locally. Only a single dense transfer crosses the bus.
  std::unique_ptr<Tensor> gathered, packed;
  if (!src->IsContiguous()) {
    gathered =
        std::make_unique<Tensor>(src->Dims(), src->Dtype(), src->GetDevice());
    gathered->CopyFrom(*src);
    src = gathered.get();
  }
  if (!dst->IsContiguous()) {
    packed =
        std::make_unique<Tensor>(dst->Dims(), dst->Dtype(), dst->GetDevice());
  } else {
    dst->MarkModified();
  }
  VLOG(2) << "CopyFrom path=staged direction=" << (h2d ? "H2D" : "D2H")
          << " gather=" << bool(gathered) << " scatter=" << bool(packed)
          << " bytes=" << bytes;
  CUDA_CHECK(cudaMemcpyAsync(packed ? packed->DataPtr() : dst->DataPtr(),
                             src->DataPtr(), bytes, kind, stream));
  // Host storage can be consumed, repurposed or freed on return. Wait for
  // this transfer before any CPU read or destruction, never the whole device.
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (packed) dst->CopyFrom(*packed);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)
REGISTER_CUDA_CAST_KERNEL(CastStrided)
REGISTER_CUDA_CAST_KERNEL(CopyStrided)
REGISTER_CUDA_CAST_KERNEL(CopyHostDeviceStrided)

#undef REGISTER_CUDA_CAST_KERNEL
